import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
from fastapi.testclient import TestClient

import app as app_module
from analytics import full_workflow
from analytics.full_workflow import STAGE_ORDER, run_full_workflow


def make_video(path: Path, seconds: int = 2, fps: int = 10) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for _ in range(seconds * fps):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    return path


def fake_result(root: Path, name: str, payload: dict) -> SimpleNamespace:
    root.mkdir(parents=True, exist_ok=True)
    summary = root / f"{name}.json"
    summary.write_text(json.dumps(payload), encoding="utf-8")
    return SimpleNamespace(
        summary_json=str(summary), output_video=str(root / "out.mp4"),
        observations_csv=str(root / "obs.csv"), evidence_path=str(root / "ev.jpg"),
        events_csv=str(root / "events.csv"),
    )


class ProgressiveWorkflowTests(unittest.TestCase):
    def _run(self, kwargs):
        calls: list[dict[str, str]] = []

        def plate_summary(clip, out, *_args, **_kw):
            return fake_result(Path(out), "plate", {
                "vehicles": [], "processing": {
                    "accepted_plates": 0, "candidate_detections": 0,
                    "valid_observations": 0,
                },
            })

        def unloading_summary(clip, out, *_args, **_kw):
            return fake_result(Path(out), "unl", {
                "activity": {"active_duration_seconds": 1, "active_ratio": 0.5},
                "workforce": {"peak_workers": 2, "average_workers": 1.5},
                "bag_count": {"vision_estimated_count": 3, "confidence_label": "LOW"},
            })

        def counter_summary(clip, out, *_args, **_kw):
            return fake_result(Path(out), "cnt", {
                "counted_bags": 4, "confidence_label": "MEDIUM", "events": [],
            })

        def fake_extract(source, destination, stage):
            Path(destination).parent.mkdir(parents=True, exist_ok=True)
            Path(destination).write_bytes(b"x")

        def on_stage(stages, started):
            calls.append({name: item["status"] for name, item in stages.items()})

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(full_workflow, "_extract_stage", fake_extract), \
                mock.patch.object(full_workflow, "analyze_video", plate_summary), \
                mock.patch.object(full_workflow, "analyze_unloading_video", unloading_summary), \
                mock.patch.object(full_workflow, "count_conveyor_bags", counter_summary):
            kwargs = kwargs(Path(tmp)) if callable(kwargs) else kwargs
            result = run_full_workflow(
                kwargs.pop("input_video", Path(tmp) / "unused.mp4"), Path(tmp) / "out",
                kwargs.pop("ranges", []), None, None, None, None, None,
                stage_callback=on_stage, **kwargs,
            )
            payload = json.loads(Path(result.summary_json).read_text(encoding="utf-8"))
        return calls, payload

    def test_per_stage_clips_publish_each_stage_progressively(self) -> None:
        def build(tmp: Path) -> dict:
            clips = {name: str(make_video(tmp / f"{name}.mp4", seconds=2 + i))
                     for i, name in enumerate(STAGE_ORDER)}
            return {"stage_sources": clips}

        calls, payload = self._run(build)
        # First publish: everything pending; last: everything completed.
        self.assertEqual(set(calls[0].values()), {"PENDING"})
        self.assertEqual(set(calls[-1].values()), {"COMPLETED"})
        # Stages finish one at a time and in order.
        self.assertIn(
            {"entry": "COMPLETED", "unloading": "RUNNING", "counter": "PENDING",
             "loading": "PENDING", "exit": "PENDING"}, calls)
        self.assertEqual(payload["input_mode"], "PER_STAGE_UPLOAD")
        self.assertEqual(payload["video_duration_seconds"], 2 + 3 + 4 + 5 + 6)
        # Gate times follow cumulative clip lengths, so Gate Out is after Gate In.
        self.assertLess(payload["stages"]["entry"]["demo_event_time_utc"],
                        payload["stages"]["exit"]["demo_event_time_utc"])

    def test_per_stage_requires_all_five_clips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clip = make_video(Path(tmp) / "a.mp4")
            with self.assertRaisesRegex(ValueError, "Missing clips"):
                run_full_workflow(
                    clip, Path(tmp) / "out", [], None, None, None, None, None,
                    stage_sources={"entry": str(clip)},
                )


class UploadApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.uploads = Path(self.tmp.name) / "uploads"
        patcher = mock.patch.object(app_module, "UPLOAD_DIR", self.uploads)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(app_module.app)

    def _upload(self, data: bytes, name: str = "clip.mp4"):
        return self.client.post(
            "/api/full-workflow/upload", content=data, headers={"X-File-Name": name}
        )

    def test_upload_reports_duration_and_reuses_identical_file(self) -> None:
        video = make_video(Path(self.tmp.name) / "src.mp4", seconds=3, fps=10)
        first = self._upload(video.read_bytes())
        self.assertEqual(first.status_code, 201, first.text)
        body = first.json()
        self.assertAlmostEqual(body["duration_seconds"], 3.0, places=1)
        self.assertTrue(Path(body["video_path"]).is_file())
        second = self._upload(video.read_bytes())
        self.assertEqual(second.json()["video_path"], body["video_path"])
        self.assertEqual(len(list(self.uploads.glob("*.mp4"))), 1)

    def test_upload_rejects_non_mp4_and_unreadable_video(self) -> None:
        self.assertEqual(self._upload(b"abc", "notes.txt").status_code, 415)
        self.assertEqual(self._upload(b"not a video", "fake.mp4").status_code, 422)
        self.assertEqual(list(self.uploads.glob("*")), [])

    def test_analyze_rejects_clips_outside_uploads_or_incomplete(self) -> None:
        outside = make_video(Path(self.tmp.name) / "outside.mp4")
        partial = {"entry": str(outside)}
        response = self.client.post("/api/full-workflow/analyze", json={"stage_videos": partial})
        self.assertEqual(response.status_code, 422)
        everything = {name: str(outside) for name in STAGE_ORDER}
        response = self.client.post("/api/full-workflow/analyze", json={"stage_videos": everything})
        self.assertEqual(response.status_code, 404)

    def test_status_exposes_partial_results_with_gate_times(self) -> None:
        partial = {
            "status": "RUNNING", "started_at_utc": "2026-12-11T10:00:00+00:00",
            "stages": {"entry": {"status": "COMPLETED", "start_seconds": 0,
                                 "demo_event_time_utc": "2026-12-11T10:00:00+00:00"},
                       "exit": {"status": "PENDING", "start_seconds": 50}},
        }
        with mock.patch.dict(app_module._full_workflow_state, {"status": "running", "partial": partial}):
            status = self.client.get("/api/full-workflow/status").json()
            self.assertEqual(status["partial"]["demo_gate_in_time_utc"], "2026-12-11T10:00:00+00:00")
            self.assertIsNotNone(status["partial"]["demo_gate_out_time_utc"])
            # Overview/chat read the in-progress run, not the previous saved one.
            self.assertEqual(app_module._available_full_workflow_summary()["stages"]["entry"]["status"], "COMPLETED")


class DemoViewTests(unittest.TestCase):
    """Reset gives a zero Overview that fills from the uploaded video; nothing is deleted."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for patcher in (
            mock.patch.object(app_module, "OVERVIEW_VIEW_PATH", Path(tmp.name) / "view.json"),
            mock.patch.object(app_module, "_view_baseline", None),
            mock.patch.dict(app_module._full_workflow_state, {}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(app_module.app)

    @staticmethod
    def _run_summary(created: str, stages_done: tuple[str, ...]) -> dict:
        metrics = {
            "entry": {"primary_plate": "UP14EH101"},
            "unloading": {"active_duration_seconds": 9.5, "estimated_bags": 4},
            "counter": {"count": 6},
            "loading": {"count": 6, "object_label": "PACKAGE"},
            "exit": {"primary_plate": "GA03AV1095"},
        }
        return {
            "created_at_utc": created, "started_at_utc": created, "status": "COMPLETED",
            "stages": {
                name: {"status": "COMPLETED" if name in stages_done else "PENDING",
                       "duration_seconds": 20.0, "start_seconds": 0.0,
                       "metrics": metrics[name] if name in stages_done else None}
                for name in STAGE_ORDER
            },
        }

    def test_reset_reads_zero_then_fills_as_stages_finish_and_restore_brings_back_records(self) -> None:
        saved = self.client.get("/api/overview").json()
        self.assertEqual(saved["view"]["mode"], "SAVED_RECORDS")

        zero = self.client.post("/api/overview/reset").json()
        self.assertEqual(zero["view"]["mode"], "DEMO")
        for key in ("gate_entries", "unloading_sessions", "loading_sessions", "exit_events",
                    "estimated_bags_pending_review", "estimated_loaded_packages",
                    "pending_actions", "vehicles_on_site", "demo_workflow_runs"):
            self.assertEqual(zero[key], 0, key)
        self.assertEqual(zero["control_completion_percent"], 0.0)
        self.assertFalse(zero["latest_demo"]["available"])

        later = (app_module._view_baseline + timedelta(seconds=5)).isoformat()
        partial = self._run_summary(later, ("entry", "unloading", "counter"))
        app_module._full_workflow_state.update(status="running", partial=partial, summary=None)
        midway = self.client.get("/api/overview").json()
        self.assertEqual(midway["gate_entries"], 1)
        self.assertEqual(midway["estimated_bags_pending_review"], 6)  # counter beats unloading
        self.assertEqual(midway["average_unloading_seconds"], 9.5)
        self.assertEqual(midway["loading_sessions"], 0)
        self.assertEqual(midway["exit_events"], 0)

        full = self._run_summary(later, STAGE_ORDER)
        app_module._full_workflow_state.update(status="completed", partial=None, summary=full)
        done = self.client.get("/api/overview").json()
        self.assertEqual(done["estimated_loaded_packages"], 6)
        self.assertEqual(done["average_loading_packages_per_minute"], 18.0)
        self.assertEqual(done["exit_events"], 1)
        self.assertEqual(done["pending_actions"], 5)
        self.assertEqual(done["latest_demo"]["completed_stages"], 5)

        restored = self.client.post("/api/overview/restore").json()
        self.assertEqual(restored["view"]["mode"], "SAVED_RECORDS")
        self.assertEqual(restored["gate_entries"], saved["gate_entries"])
        self.assertEqual(restored["estimated_bags_pending_review"], saved["estimated_bags_pending_review"])

    def test_verifying_stages_updates_verification_health(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            app_module, "VERIFICATIONS_PATH", Path(tmp) / "verifications.json"
        ):
            self.client.post("/api/overview/reset")
            later = (app_module._view_baseline + timedelta(seconds=5)).isoformat()
            app_module._full_workflow_state.update(
                status="completed", partial=None, summary=self._run_summary(later, STAGE_ORDER))

            def checks():
                data = self.client.get("/api/overview").json()
                return {c["key"]: c["complete"] for c in data["control_checks"]}, data

            done, data = checks()
            self.assertEqual(sum(done.values()), 0)
            self.assertEqual(data["pending_actions"], 5)

            verify = lambda stage, **body: self.client.patch(  # noqa: E731
                f"/api/full-workflow/stage/{stage}/verify", json=body)
            self.assertEqual(verify("entry", action="VERIFY").status_code, 200)
            done, data = checks()
            self.assertEqual(done["gate_review"], 1)
            self.assertEqual(data["pending_actions"], 4)

            edited = verify("counter", action="EDIT", value="5").json()["verification"]
            self.assertTrue(edited["edited"])
            self.assertEqual(verify("loading", action="EDIT", value=7).status_code, 200)
            self.assertEqual(verify("exit", action="EDIT", value="ga 03 av 1095").json()["verification"]["value"], "GA03AV1095")
            done, data = checks()
            self.assertEqual(
                {k: done[k] for k in ("gate_review", "unloading_review", "loading_review", "exit_review")},
                {"gate_review": 1, "unloading_review": 1, "loading_review": 1, "exit_review": 1})
            self.assertEqual(done["journey_match"], 0)  # a demo never claims a real journey match
            self.assertEqual(data["verified_bags"], 5)
            self.assertEqual(data["verified_loaded_packages"], 7)
            self.assertEqual(data["latest_demo"]["exit_plate"], "GA03AV1095")
            # Stage data carries the verification so the Full Demo cards can show it.
            stages = self.client.get("/api/full-workflow/status").json()["summary"]["stages"]
            self.assertEqual(stages["counter"]["verification"]["value"], 5)

            self.assertEqual(verify("counter", action="UNDO").status_code, 200)
            self.assertEqual(checks()[0]["unloading_review"], 0)

            # Guard rails
            self.assertEqual(verify("bogus", action="VERIFY").status_code, 404)
            self.assertEqual(verify("entry", action="APPROVE").status_code, 422)
            self.assertEqual(verify("entry", action="EDIT", value="A1").status_code, 422)
            self.assertEqual(verify("loading", action="EDIT", value="many").status_code, 422)
            self.assertEqual(verify("loading", action="EDIT", value=-3).status_code, 422)
            self.assertEqual(verify("loading", action="EDIT").status_code, 422)

    def test_cannot_verify_a_stage_that_has_not_finished(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            app_module, "VERIFICATIONS_PATH", Path(tmp) / "verifications.json"
        ):
            self.client.post("/api/overview/reset")
            later = (app_module._view_baseline + timedelta(seconds=5)).isoformat()
            app_module._full_workflow_state.update(
                status="running", partial=self._run_summary(later, ("entry",)), summary=None)
            self.assertEqual(self.client.patch(
                "/api/full-workflow/stage/entry/verify", json={"action": "VERIFY"}).status_code, 200)
            self.assertEqual(self.client.patch(
                "/api/full-workflow/stage/exit/verify", json={"action": "VERIFY"}).status_code, 409)

    def test_runs_from_before_the_reset_are_hidden(self) -> None:
        self.client.post("/api/overview/reset")
        earlier = (app_module._view_baseline - timedelta(hours=1)).isoformat()
        app_module._full_workflow_state.update(
            status="completed", partial=None, summary=self._run_summary(earlier, STAGE_ORDER))
        self.assertEqual(self.client.get("/api/overview").json()["gate_entries"], 0)

    def test_reset_is_refused_while_an_analysis_is_running(self) -> None:
        app_module._full_workflow_state.update(status="running")
        self.assertEqual(self.client.post("/api/overview/reset").status_code, 409)
        self.assertIsNone(app_module._view_baseline)


if __name__ == "__main__":
    unittest.main()

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from storage.gate_event_store import GateEventStore


class GateEventStoreTests(unittest.TestCase):
    def _summary(self, evidence_path: Path) -> dict:
        return {
            "created_at_utc": "2026-12-09T12:00:00+00:00",
            "input_video": "D:/videos/gate.mp4",
            "vehicles": [
                {
                    "track_id": 10,
                    "final_plate": "UP1AEH101",
                    "accepted": True,
                    "vote_count": 4,
                    "mean_ocr_confidence": 0.77,
                    "best_detection_confidence": 0.83,
                    "first_seen_seconds": 6.833,
                    "decision_method": "valid_anchor_fuzzy_support",
                    "best_crop_path": str(evidence_path),
                },
                {"track_id": 11, "accepted": False},
            ],
        }

    def test_records_idempotent_entry_and_operator_correction(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = GateEventStore(root / "events.db")
            summary = self._summary(root / "crop.jpg")
            first_ids = store.record_analysis(summary)
            second_ids = store.record_analysis(summary)
            self.assertEqual(first_ids, second_ids)
            self.assertEqual(len(store.list_events()), 1)
            reviewed = store.review_event(first_ids[0], "CONFIRMED", "UP14EM1001")
            self.assertEqual(reviewed["display_plate"], "UP14EM1001")
            self.assertEqual(reviewed["review_status"], "CONFIRMED")

    def test_links_idempotent_unloading_session_to_gate_entry(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = GateEventStore(root / "events.db")
            gate_event_id = store.record_analysis(self._summary(root / "plate.jpg"))[0]
            unloading = {
                "created_at_utc": "2026-12-09T12:10:00+00:00",
                "input_video": "D:/videos/unloading.mp4",
                "unloading_mode": "MANUAL",
                "activity": {
                    "unloading_detected": True,
                    "active_duration_seconds": 14.5,
                    "active_ratio": 0.95,
                },
                "workforce": {"average_workers": 4.2, "peak_workers": 7},
                "bag_count": {
                    "vision_estimated_count": 4,
                    "confidence_label": "LOW",
                    "method": "counting_zone_motion_cycles",
                },
                "vehicle_seen": True,
                "evidence_path": str(root / "unloading.jpg"),
                "output_video": str(root / "annotated.mp4"),
                "summary_json": str(root / "summary.json"),
            }
            first_id = store.record_unloading_analysis(unloading, gate_event_id)
            second_id = store.record_unloading_analysis(unloading, gate_event_id)
            self.assertEqual(first_id, second_id)
            sessions = store.list_unloading_sessions()
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["display_plate"], "UP1AEH101")
            self.assertEqual(sessions[0]["peak_workers"], 7)
            self.assertTrue(sessions[0]["unloading_detected"])
            self.assertEqual(sessions[0]["vision_estimated_bag_count"], 4)
            self.assertEqual(sessions[0]["bag_count_confidence"], "LOW")
            counter_summary = {
                "counted_bags": 6,
                "confidence_label": "MEDIUM",
                "method": "contrast_line_crossing",
                "input_video": str(root / "counter.mp4"),
                "output_video": str(root / "counter_annotated.mp4"),
                "summary_json": str(root / "counter_summary.json"),
            }
            counted = store.attach_bag_counter_result(first_id, counter_summary)
            self.assertEqual(counted["vision_estimated_bag_count"], 6)
            self.assertEqual(counted["bag_count_method"], "contrast_line_crossing")
            updated = store.update_unloading_kpis(first_id, 100, 98, 60.0, "Verified tally")
            self.assertEqual(updated["actual_bag_count"], 100)
            self.assertEqual(updated["bag_variance"], 2)
            self.assertEqual(updated["total_paddy_weight_kg"], 6000.0)
            self.assertAlmostEqual(updated["seconds_per_bag"], 0.145)
            self.assertEqual(updated["count_method"], "OPERATOR_VERIFIED")

    def test_records_and_verifies_outbound_loading_session(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = GateEventStore(root / "events.db")
            summary = {
                "input_video": str(root / "loading.mp4"),
                "output_video": str(root / "annotated.mp4"),
                "summary_json": str(root / "summary.json"),
                "events_csv": str(root / "events.csv"),
                "created_at_utc": "2026-12-10T06:00:00+00:00",
                "counted_bags": 6,
                "method": "contrast_line_crossing",
                "confidence_label": "MEDIUM",
                "counting": {"event_window_seconds": 15.0},
                "video": {"duration_seconds": 20.0},
            }
            first_id = store.record_loading_session(
                summary, "TN01AB1234", "SO-100", "Rice cartons", "Customer A", 6, 25
            )
            second_id = store.record_loading_session(
                summary, "TN01AB1234", "SO-100", "Rice cartons", "Customer A", 6, 25
            )
            self.assertEqual(first_id, second_id)
            session = store.get_loading_session(first_id)
            self.assertEqual(session["vision_count"], 6)
            self.assertEqual(session["packages_per_minute"], 24.0)
            self.assertEqual(session["total_loaded_weight_kg"], 150.0)
            verified = store.verify_loading_session(first_id, 5, "Operator checked")
            self.assertEqual(verified["review_status"], "VERIFIED")
            self.assertEqual(verified["display_count"], 5)
            self.assertEqual(verified["count_variance"], -1)

    def test_exit_event_matches_existing_vehicle_journey(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = GateEventStore(root / "events.db")
            entry_summary = self._summary(root / "entry.jpg")
            entry_id = store.record_analysis(entry_summary)[0]
            store.review_event(entry_id, "CONFIRMED", "UP1AEH101")
            loading_summary = {
                "input_video": str(root / "loading.mp4"),
                "output_video": str(root / "loading_annotated.mp4"),
                "summary_json": str(root / "loading.json"),
                "events_csv": str(root / "loading.csv"),
                "created_at_utc": "2026-12-09T12:20:00+00:00",
                "counted_bags": 10,
                "method": "contrast_line_crossing",
                "confidence_label": "MEDIUM",
                "counting": {"event_window_seconds": 30.0},
                "video": {"duration_seconds": 35.0},
            }
            loading_id = store.record_loading_session(
                loading_summary, "UP1AEH101", "DO-9", "Rice bags", None, 10, 25
            )
            exit_summary = self._summary(root / "exit.jpg")
            exit_summary["input_video"] = "D:/videos/exit.mp4"
            exit_summary["created_at_utc"] = "2026-12-09T13:00:00+00:00"
            exit_id = store.record_analysis(exit_summary, "EXIT")[0]
            candidate = store.list_exit_events()[0]
            self.assertEqual(candidate["match_status"], "CANDIDATE_MATCH")
            self.assertEqual(candidate["matched_entry_event_id"], entry_id)
            self.assertEqual(candidate["matched_loading_session_id"], loading_id)
            reviewed = store.review_exit_event(
                exit_id, "CONFIRMED", "UP1AEH101", "Security verified"
            )
            self.assertEqual(reviewed["match_status"], "MATCHED")
            self.assertEqual(reviewed["dwell_seconds"], 3600.0)
            self.assertEqual(len(store.list_events(event_type="ENTRY")), 1)
            self.assertEqual(len(store.list_events(event_type="EXIT")), 1)

    def test_records_demo_workflow_without_creating_production_events(self) -> None:
        with TemporaryDirectory() as directory:
            store = GateEventStore(Path(directory) / "events.db")
            stages = {
                name: {
                    "start_seconds": float(index * 10),
                    "end_seconds": float((index + 1) * 10),
                    "status": "COMPLETED",
                }
                for index, name in enumerate(
                    ("entry", "unloading", "counter", "loading", "exit")
                )
            }
            summary = {
                "input_video": "D:/videos/full.mp4",
                "status": "COMPLETED",
                "summary_json": "D:/reports/full.json",
                "created_at_utc": "2026-12-10T12:00:00+00:00",
                "stages": stages,
            }
            first = store.record_demo_workflow(summary)
            second = store.record_demo_workflow(summary)
            self.assertEqual(first, second)
            self.assertEqual(len(store.list_demo_workflows()), 1)
            self.assertEqual(store.list_events(), [])


if __name__ == "__main__":
    unittest.main()

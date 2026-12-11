"""Sequential orchestration for a stitched five-stage demonstration video."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable

import cv2

from analytics.conveyor_bag_counter import BagCounterConfig, count_conveyor_bags
from analytics.unloading_analyzer import UnloadingAnalysisConfig, analyze_unloading_video
from analytics.video_analyzer import VideoAnalysisConfig, analyze_video


ProgressCallback = Callable[[float, str, str], None]
StageCallback = Callable[[dict[str, dict[str, Any]], str], None]
STAGE_ORDER = ("entry", "unloading", "counter", "loading", "exit")


@dataclass(frozen=True)
class WorkflowStageRange:
    name: str
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class FullWorkflowResult:
    input_video: str
    output_dir: str
    summary_json: str
    status: str
    elapsed_seconds: float
    stages: dict[str, dict[str, Any]]


def _video_duration(path: Path) -> float:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open combined video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if fps <= 0 or frames <= 0:
        raise ValueError("Combined video has invalid metadata")
    return frames / fps


def validate_stage_ranges(
    ranges: list[WorkflowStageRange], video_duration: float
) -> list[WorkflowStageRange]:
    if [item.name for item in ranges] != list(STAGE_ORDER):
        raise ValueError(f"Stages must be ordered as: {', '.join(STAGE_ORDER)}")
    previous_end = 0.0
    for item in ranges:
        if item.start_seconds < 0 or item.end_seconds <= item.start_seconds:
            raise ValueError(f"Invalid time range for {item.name}")
        if item.start_seconds + 0.05 < previous_end:
            raise ValueError(f"Stage {item.name} overlaps the previous stage")
        if item.end_seconds > video_duration + 0.25:
            raise ValueError(
                f"Stage {item.name} ends after the video ({video_duration:.2f}s)"
            )
        previous_end = item.end_seconds
    return ranges


def _extract_stage(source: Path, destination: Path, stage: WorkflowStageRange) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to split the combined workflow video")
    duration = stage.end_seconds - stage.start_seconds
    command = [
        ffmpeg,
        "-y",
        "-ss",
        f"{stage.start_seconds:.3f}",
        "-i",
        str(source),
        "-t",
        f"{duration:.3f}",
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0 or not destination.is_file():
        detail = completed.stderr.strip().splitlines()[-1] if completed.stderr else "unknown error"
        raise RuntimeError(f"Could not extract {stage.name} stage: {detail}")


def _read_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_full_workflow(
    input_video: str | Path,
    output_dir: str | Path,
    ranges: list[WorkflowStageRange],
    video_config: VideoAnalysisConfig,
    unloading_config: UnloadingAnalysisConfig,
    counter_config: BagCounterConfig,
    loading_config: BagCounterConfig,
    exit_video_config: VideoAnalysisConfig,
    progress_callback: ProgressCallback | None = None,
    stage_callback: StageCallback | None = None,
    stage_sources: dict[str, str | Path] | None = None,
) -> FullWorkflowResult:
    """Run all five stages.

    ``stage_sources`` switches to per-stage mode: each stage analyses its own
    uploaded clip from 0 s to the clip's end, and ``ranges`` is ignored.
    ``stage_callback(stages, started_at_utc_iso)`` fires whenever a stage
    changes state so callers can publish results progressively.
    """
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    clip_sources: dict[str, Path] = {}
    if stage_sources:
        missing = [name for name in STAGE_ORDER if name not in stage_sources]
        if missing:
            raise ValueError(f"Missing clips for stages: {', '.join(missing)}")
        validated = []
        for name in STAGE_ORDER:
            clip = Path(stage_sources[name]).expanduser().resolve()
            if not clip.is_file():
                raise FileNotFoundError(f"{name.title()} clip not found: {clip}")
            clip_sources[name] = clip
            validated.append(WorkflowStageRange(name, 0.0, round(_video_duration(clip), 3)))
        source = clip_sources["entry"]
        duration = sum(item.end_seconds for item in validated)
        input_mode = "PER_STAGE_UPLOAD"
    else:
        source = Path(input_video).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Combined workflow video not found: {source}")
        duration = _video_duration(source)
        validated = validate_stage_ranges(ranges, duration)
        input_mode = "STITCHED_VIDEO"
    started = time.perf_counter()
    started_at_utc = datetime.now(timezone.utc)
    stages: dict[str, dict[str, Any]] = {}

    # Offset used for the demo clock: the video offset when stitched, or the
    # cumulative length of the earlier clips when each stage has its own clip.
    event_offsets: dict[str, float] = {}
    running_offset = 0.0
    for item in validated:
        event_offsets[item.name] = running_offset if stage_sources else item.start_seconds
        running_offset += item.end_seconds

    def event_time(name: str) -> str:
        return (started_at_utc + timedelta(seconds=event_offsets[name])).isoformat()

    def notify(overall: float, stage: str, message: str) -> None:
        if progress_callback:
            progress_callback(min(max(overall, 0.0), 1.0), stage, message)

    def publish() -> None:
        if stage_callback:
            stage_callback(stages, started_at_utc.isoformat())

    # Every stage exists from the start so a live view can show it as pending.
    for item in validated:
        stages[item.name] = {
            "name": item.name,
            "status": "PENDING",
            "start_seconds": item.start_seconds,
            "end_seconds": item.end_seconds,
            "duration_seconds": round(item.end_seconds - item.start_seconds, 3),
            "demo_event_time_utc": event_time(item.name),
            "error": None,
        }
    publish()

    for index, stage in enumerate(validated):
        stage_root = destination / stage.name
        clip_path = stage_root / f"{stage.name}_segment.mp4"
        stage_state: dict[str, Any] = {
            "name": stage.name,
            "status": "RUNNING",
            "start_seconds": stage.start_seconds,
            "end_seconds": stage.end_seconds,
            "duration_seconds": round(stage.end_seconds - stage.start_seconds, 3),
            "demo_event_time_utc": event_time(stage.name),
            "segment_video": str(clip_path),
            "error": None,
        }
        stages[stage.name] = stage_state
        publish()
        base_progress = index / len(validated)
        span = 1.0 / len(validated)
        try:
            notify(base_progress, stage.name, f"Extracting {stage.name} segment")
            _extract_stage(clip_sources.get(stage.name, source), clip_path, stage)

            def stage_progress(value: float, message: str) -> None:
                notify(base_progress + span * value, stage.name, message)

            analysis_dir = stage_root / "analysis"
            if stage.name in {"entry", "exit"}:
                stage_video_config = exit_video_config if stage.name == "exit" else video_config
                result = analyze_video(
                    clip_path, analysis_dir, stage_video_config, stage_progress
                )
                summary = _read_json(result.summary_json)
                vehicles = summary.get("vehicles", [])
                accepted = [item for item in vehicles if item.get("accepted")]
                review_candidates = [
                    item
                    for item in vehicles
                    if item.get("final_plate") not in {None, "", "reading..."}
                    and item.get("decision_method") != "none"
                ]
                ranked = accepted or review_candidates
                primary = max(
                    ranked,
                    key=lambda item: (
                        int(item.get("vote_count", 0)),
                        float(item.get("mean_ocr_confidence", 0.0)),
                    ),
                    default=None,
                )
                stage_state["output_video"] = result.output_video
                stage_state["summary_json"] = result.summary_json
                stage_state["observations_csv"] = result.observations_csv
                stage_state["metrics"] = {
                    "accepted_plates": summary["processing"]["accepted_plates"],
                    "primary_plate": primary.get("final_plate") if primary else None,
                    "primary_plate_status": (
                        "ACCEPTED" if primary and primary.get("accepted") else "REVIEW_REQUIRED"
                    ),
                    "plate_candidates": [
                        {
                            "plate": item.get("final_plate"),
                            "accepted": bool(item.get("accepted")),
                            "votes": int(item.get("vote_count", 0)),
                            "confidence": float(item.get("mean_ocr_confidence", 0.0)),
                        }
                        for item in review_candidates
                    ],
                    "candidate_detections": summary["processing"]["candidate_detections"],
                    "ignored_by_roi_and_geometry": summary["processing"].get(
                        "ignored_by_roi_and_geometry", 0
                    ),
                    "valid_observations": summary["processing"]["valid_observations"],
                    "target_view": summary.get("view_filter", {}).get("target_view", "ANY"),
                    "roi_label": summary.get("view_filter", {}).get("roi_label"),
                }
            elif stage.name == "unloading":
                result = analyze_unloading_video(
                    clip_path, analysis_dir, unloading_config, "MIXED_DEMO", stage_progress
                )
                summary = _read_json(result.summary_json)
                stage_state["output_video"] = result.output_video
                stage_state["summary_json"] = result.summary_json
                stage_state["observations_csv"] = result.observations_csv
                stage_state["evidence_path"] = result.evidence_path
                stage_state["metrics"] = {
                    "active_duration_seconds": summary["activity"]["active_duration_seconds"],
                    "peak_workers": summary["workforce"]["peak_workers"],
                    "average_workers": summary["workforce"]["average_workers"],
                    "estimated_bags": summary["bag_count"]["vision_estimated_count"],
                    "activity_ratio": summary["activity"]["active_ratio"],
                    "count_confidence": summary["bag_count"]["confidence_label"],
                }
            else:
                config = counter_config if stage.name == "counter" else loading_config
                result = count_conveyor_bags(clip_path, analysis_dir, config, stage_progress)
                summary = _read_json(result.summary_json)
                stage_state["output_video"] = result.output_video
                stage_state["summary_json"] = result.summary_json
                stage_state["events_csv"] = result.events_csv
                stage_state["metrics"] = {
                    "count": summary["counted_bags"],
                    "confidence": summary["confidence_label"],
                    "object_label": summary.get("object_label", "BAG"),
                    "method": summary.get("method"),
                    "direction": summary.get("counting", {}).get("direction"),
                    "evidence_count": summary.get("counting", {}).get(
                        "evidence_images", len(summary.get("events", []))
                    ),
                    "requires_operator_verification": summary.get(
                        "requires_operator_verification", True
                    ),
                    "events": summary.get("events", []),
                }
            stage_state["status"] = "COMPLETED"
            notify(base_progress + span, stage.name, f"{stage.name.title()} complete")
        except Exception as exc:
            stage_state["status"] = "FAILED"
            stage_state["error"] = f"{type(exc).__name__}: {exc}"
            notify(base_progress + span, stage.name, f"{stage.name.title()} failed; continuing")
        publish()

    failed = [name for name, value in stages.items() if value["status"] == "FAILED"]
    status = "COMPLETED" if not failed else "COMPLETED_WITH_WARNINGS"
    elapsed = round(time.perf_counter() - started, 3)
    summary_path = destination / "full_workflow_summary.json"
    payload = {
        "workflow_type": "STITCHED_VIDEO_DEMO",
        "demo_notice": (
            "Stage clips may contain different vehicles. Results demonstrate the workflow "
            "and must not be treated as one production vehicle journey."
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "started_at_utc": started_at_utc.isoformat(),
        "time_basis": "DEMO_ANALYSIS_CLOCK_PLUS_VIDEO_OFFSET",
        "input_mode": input_mode,
        "input_video": str(source),
        "video_duration_seconds": round(duration, 3),
        "status": status,
        "elapsed_seconds": elapsed,
        "failed_stages": failed,
        "stages": stages,
    }
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return FullWorkflowResult(
        input_video=str(source),
        output_dir=str(destination),
        summary_json=str(summary_path),
        status=status,
        elapsed_seconds=elapsed,
        stages=stages,
    )


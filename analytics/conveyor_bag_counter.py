"""Fixed-camera conveyor bag counter with an upgrade path to custom YOLO tracking."""

from __future__ import annotations

import csv
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Callable

import cv2
import numpy as np


ProgressCallback = Callable[[float, str], None]


@dataclass(frozen=True)
class BagCounterConfig:
    counter_method: str = "contrast_line_crossing"
    workflow_label: str = "PADDY BAG COUNTER"
    object_label: str = "PADDY BAG"
    line_y_ratio: float = 0.73
    line_left_ratio: float = 0.36
    line_right_ratio: float = 0.56
    line_band_height_ratio: float = 0.035
    light_pixel_threshold: int = 90
    occupancy_high_threshold: float = 0.45
    occupancy_low_threshold: float = 0.25
    smoothing_frames: int = 3
    minimum_event_gap_seconds: float = 0.5
    minimum_clear_frames: int = 3
    counting_direction_label: str = "TOWARD VEHICLE"
    custom_model_path: str = "models/bag_detector_best.pt"

    def __post_init__(self) -> None:
        if not 0 < self.line_y_ratio < 1:
            raise ValueError("line_y_ratio must be between zero and one")
        if not 0 <= self.line_left_ratio < self.line_right_ratio <= 1:
            raise ValueError("Line horizontal ratios are invalid")
        if not 0 < self.line_band_height_ratio < 0.25:
            raise ValueError("line_band_height_ratio is invalid")
        if not 0 <= self.occupancy_low_threshold < self.occupancy_high_threshold <= 1:
            raise ValueError("Occupancy thresholds are invalid")
        if self.smoothing_frames <= 0:
            raise ValueError("smoothing_frames must be positive")
        if self.minimum_event_gap_seconds < 0:
            raise ValueError("minimum_event_gap_seconds cannot be negative")
        if self.minimum_clear_frames <= 0:
            raise ValueError("minimum_clear_frames must be positive")


@dataclass(frozen=True)
class BagCounterResult:
    input_video: str
    output_video: str
    summary_json: str
    events_csv: str
    counted_bags: int
    elapsed_seconds: float
    method: str
    confidence_label: str


def _browser_video(raw_path: Path, output_path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return raw_path
    result = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(raw_path), "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "23", "-pix_fmt", "yuv420p", str(output_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0 and output_path.is_file():
        raw_path.unlink(missing_ok=True)
        return output_path
    return raw_path


def count_conveyor_bags(
    video_path: str | Path,
    output_dir: str | Path,
    config: BagCounterConfig | None = None,
    progress_callback: ProgressCallback | None = None,
) -> BagCounterResult:
    """Count separated light-coloured bags crossing a calibrated conveyor line."""

    config = config or BagCounterConfig()
    source = Path(video_path).resolve()
    destination = Path(output_dir).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Counter video not found: {source}")
    destination.mkdir(parents=True, exist_ok=True)
    evidence_dir = destination / "event_evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open counter video: {source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("Counter video reports invalid dimensions")

    line_y = int(height * config.line_y_ratio)
    line_left = int(width * config.line_left_ratio)
    line_right = int(width * config.line_right_ratio)
    half_band = max(2, int(height * config.line_band_height_ratio / 2))
    band_top = max(0, line_y - half_band)
    band_bottom = min(height, line_y + half_band)

    raw_video = destination / "bag_counter_cv.mp4"
    output_video = destination / "bag_counter_annotated.mp4"
    writer = cv2.VideoWriter(
        str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create counter output: {raw_video}")

    occupancy_window: deque[float] = deque(maxlen=config.smoothing_frames)
    count = 0
    armed = True
    events: list[dict[str, float | int | str | None]] = []
    last_event_frame = -10_000_000
    clear_streak = config.minimum_clear_frames
    minimum_event_gap_frames = int(fps * config.minimum_event_gap_seconds)
    frame_index = 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            band = frame[band_top:band_bottom, line_left:line_right]
            gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
            occupancy = float(np.mean(gray > config.light_pixel_threshold))
            occupancy_window.append(occupancy)
            smoothed = float(np.mean(occupancy_window))

            counted_now = False
            event_now: dict[str, float | int | str | None] | None = None
            if (
                armed
                and smoothed >= config.occupancy_high_threshold
                and frame_index - last_event_frame >= minimum_event_gap_frames
            ):
                count += 1
                counted_now = True
                armed = False
                gap_seconds = (
                    round((frame_index - last_event_frame) / fps, 3)
                    if events else None
                )
                last_event_frame = frame_index
                clear_streak = 0
                confidence_score = min(
                    0.95,
                    0.60
                    + 0.35
                    * max(0.0, smoothed - config.occupancy_high_threshold)
                    / max(1e-6, 1.0 - config.occupancy_high_threshold),
                )
                event_now = {
                    "bag_number": count,
                    "frame": frame_index,
                    "timestamp_seconds": round(frame_index / fps, 3),
                    "occupancy": round(smoothed, 6),
                    "confidence_score": round(confidence_score, 3),
                    "direction": config.counting_direction_label,
                    "gap_from_previous_seconds": gap_seconds,
                    "evidence_path": None,
                    "review_status": "REVIEW_REQUIRED",
                }
                events.append(event_now)
            elif not armed:
                if smoothed <= config.occupancy_low_threshold:
                    clear_streak += 1
                    if clear_streak >= config.minimum_clear_frames:
                        armed = True
                else:
                    clear_streak = 0

            color = (50, 220, 110) if armed else (0, 190, 255)
            cv2.rectangle(
                frame, (line_left, band_top), (line_right, band_bottom), color, 2
            )
            cv2.line(frame, (line_left, line_y), (line_right, line_y), (255, 90, 220), 3)
            cv2.rectangle(frame, (12, 12), (390, 125), (8, 16, 12), -1)
            cv2.putText(
                frame, f"{config.object_label} COUNT: {count}", (24, 47),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (70, 235, 130), 2, cv2.LINE_AA,
            )
            cv2.putText(
                frame, f"Line occupancy: {smoothed:.2f}", (24, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 245, 239), 1, cv2.LINE_AA,
            )
            if counted_now:
                cv2.putText(
                    frame, f"{config.object_label} COUNTED", (width - 260, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA,
                )
            cv2.putText(
                frame,
                f"FLOW: {config.counting_direction_label}",
                (24, 108),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (235, 245, 239),
                1,
                cv2.LINE_AA,
            )
            if event_now is not None:
                evidence_path = evidence_dir / f"package_{count:03d}_frame_{frame_index:06d}.jpg"
                cv2.imwrite(str(evidence_path), frame)
                event_now["evidence_path"] = str(evidence_path)
            writer.write(frame)
            frame_index += 1
            if progress_callback and (frame_index % 15 == 0 or frame_index == total_frames):
                progress_callback(
                    min(0.99, frame_index / max(total_frames, 1)),
                    f"Counting conveyor frame {frame_index}/{total_frames}",
                )
    finally:
        capture.release()
        writer.release()

    elapsed = time.perf_counter() - started
    browser_output = _browser_video(raw_video, output_video)
    events_path = destination / "bag_count_events.csv"
    with events_path.open("w", newline="", encoding="utf-8") as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=[
            "bag_number", "frame", "timestamp_seconds", "occupancy",
            "confidence_score", "direction", "gap_from_previous_seconds",
            "evidence_path", "review_status",
        ])
        csv_writer.writeheader()
        csv_writer.writerows(events)

    summary_path = destination / "bag_counter_summary.json"
    event_window_seconds = (
        float(events[-1]["timestamp_seconds"]) - float(events[0]["timestamp_seconds"])
        if len(events) >= 2
        else round(total_frames / fps, 3)
    )
    summary = {
        "input_video": str(source),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "counted_bags": count,
        "object_label": config.object_label,
        "workflow_label": config.workflow_label,
        "method": config.counter_method,
        "confidence_label": "MEDIUM",
        "requires_operator_verification": True,
        "events": events,
        "counting": {
            "first_crossing_seconds": events[0]["timestamp_seconds"] if events else None,
            "last_crossing_seconds": events[-1]["timestamp_seconds"] if events else None,
            "event_window_seconds": round(event_window_seconds, 3),
            "direction": config.counting_direction_label,
            "minimum_clear_frames": config.minimum_clear_frames,
            "duplicate_guard_seconds": config.minimum_event_gap_seconds,
            "evidence_images": len(events),
        },
        "video": {
            "fps": round(fps, 3), "total_frames": total_frames,
            "duration_seconds": round(total_frames / fps, 3),
            "width": width, "height": height,
        },
        "line": {
            "y_ratio": config.line_y_ratio,
            "left_ratio": config.line_left_ratio,
            "right_ratio": config.line_right_ratio,
            "occupancy_high_threshold": config.occupancy_high_threshold,
            "occupancy_low_threshold": config.occupancy_low_threshold,
        },
        "output_video": str(browser_output),
        "events_csv": str(events_path),
        "summary_json": str(summary_path),
        "processing_seconds": round(elapsed, 3),
        "production_model_ready": Path(config.custom_model_path).is_file(),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if progress_callback:
        progress_callback(1.0, "Conveyor bag counting complete")
    return BagCounterResult(
        input_video=str(source), output_video=str(browser_output),
        summary_json=str(summary_path), events_csv=str(events_path),
        counted_bags=count, elapsed_seconds=round(elapsed, 3),
        method=config.counter_method, confidence_label="MEDIUM",
    )

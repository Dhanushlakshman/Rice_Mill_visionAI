"""Entry-linked paddy unloading activity analytics for the local POC."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable

import cv2
import numpy as np
from ultralytics import YOLO


ProgressCallback = Callable[[float, str], None]
VEHICLE_CLASSES = {2, 5, 7}  # COCO car, bus, truck


@dataclass(frozen=True)
class UnloadingAnalysisConfig:
    model_path: str = "yolo11n.pt"
    detector_confidence: float = 0.20
    detector_iou: float = 0.45
    image_size: int = 640
    device: int | str = 0
    motion_interval_frames: int = 3
    detection_interval_frames: int = 15
    motion_pixel_threshold: int = 20
    motion_ratio_threshold: float = 0.04
    minimum_persons: int = 1
    activity_hold_seconds: float = 1.0
    roi_left_ratio: float = 0.0
    roi_top_ratio: float = 0.0
    roi_right_ratio: float = 1.0
    roi_bottom_ratio: float = 1.0
    bag_count_enabled: bool = True
    bag_peak_percentile: float = 70.0
    conveyor_count_zone: tuple[float, float, float, float] = (0.35, 0.20, 0.65, 0.50)
    manual_count_zone: tuple[float, float, float, float] = (0.00, 0.25, 0.45, 0.58)
    conveyor_min_event_gap_seconds: float = 3.0
    manual_min_event_gap_seconds: float = 1.8

    def __post_init__(self) -> None:
        if self.motion_interval_frames <= 0 or self.detection_interval_frames <= 0:
            raise ValueError("Analysis intervals must be positive")
        if not (
            0 <= self.roi_left_ratio < self.roi_right_ratio <= 1
            and 0 <= self.roi_top_ratio < self.roi_bottom_ratio <= 1
        ):
            raise ValueError("ROI ratios must define a valid normalized rectangle")
        for zone in (self.conveyor_count_zone, self.manual_count_zone):
            if not (0 <= zone[0] < zone[2] <= 1 and 0 <= zone[1] < zone[3] <= 1):
                raise ValueError("Bag counting zones must be normalized rectangles")
        if not 0 < self.bag_peak_percentile < 100:
            raise ValueError("bag_peak_percentile must be between 0 and 100")


@dataclass(frozen=True)
class UnloadingAnalysisResult:
    input_video: str
    output_video: str
    summary_json: str
    observations_csv: str
    evidence_path: str
    unloading_detected: bool
    active_duration_seconds: float
    peak_workers: int
    vision_estimated_bag_count: int
    bag_count_confidence: str
    elapsed_seconds: float


def _transcode_for_browser(raw_path: Path, output_path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return raw_path
    conversion = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(raw_path), "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            str(output_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if conversion.returncode == 0 and output_path.is_file():
        raw_path.unlink(missing_ok=True)
        return output_path
    return raw_path


def _activity_segments(active_flags: list[bool], fps: float) -> list[dict[str, float]]:
    segments: list[dict[str, float]] = []
    start: int | None = None
    for index, active in enumerate(active_flags + [False]):
        if active and start is None:
            start = index
        elif not active and start is not None:
            segments.append(
                {
                    "start_seconds": round(start / fps, 3),
                    "end_seconds": round(index / fps, 3),
                    "duration_seconds": round((index - start) / fps, 3),
                }
            )
            start = None
    return segments


def _estimate_bag_cycles(
    motion_signal: list[float], fps: float, percentile: float, minimum_gap_seconds: float
) -> tuple[list[int], float]:
    """Estimate bag passages from separated motion-energy peaks in a fixed zone."""

    if len(motion_signal) < 11:
        return [], 0.0
    values = np.asarray(motion_signal, dtype=float)
    smoothed = np.convolve(values, np.ones(9, dtype=float) / 9.0, mode="same")
    threshold = float(np.percentile(smoothed, percentile))
    candidates = [
        index
        for index in range(5, len(smoothed) - 5)
        if smoothed[index] >= threshold
        and smoothed[index] == np.max(smoothed[index - 5 : index + 6])
    ]
    candidates.sort(key=lambda index: float(smoothed[index]), reverse=True)
    minimum_gap = max(1, int(fps * minimum_gap_seconds))
    selected: list[int] = []
    for index in candidates:
        if all(abs(index - existing) > minimum_gap for existing in selected):
            selected.append(index)
    return sorted(selected), threshold


def analyze_unloading_video(
    video_path: str | Path,
    output_dir: str | Path,
    config: UnloadingAnalysisConfig | None = None,
    unloading_mode: str = "UNSPECIFIED",
    progress_callback: ProgressCallback | None = None,
) -> UnloadingAnalysisResult:
    """Detect worker-supported unloading activity and produce auditable artifacts."""

    config = config or UnloadingAnalysisConfig()
    source = Path(video_path).resolve()
    destination = Path(output_dir).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Unloading video not found: {source}")
    destination.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("Video reports invalid frame dimensions")

    x1 = int(width * config.roi_left_ratio)
    y1 = int(height * config.roi_top_ratio)
    x2 = int(width * config.roi_right_ratio)
    y2 = int(height * config.roi_bottom_ratio)
    raw_video = destination / "unloading_annotated_cv.mp4"
    browser_video = destination / "unloading_annotated.mp4"
    writer = cv2.VideoWriter(
        str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {raw_video}")

    if progress_callback:
        progress_callback(0.02, "Loading worker and vehicle detector")
    detector = YOLO(config.model_path)
    frame_index = 0
    previous_gray: np.ndarray | None = None
    motion_ratio = 0.0
    boxes: list[tuple[int, int, int, int, str, float]] = []
    person_count = 0
    vehicle_count = 0
    person_samples: list[int] = []
    observations: list[dict[str, Any]] = []
    active_flags: list[bool] = []
    last_raw_active = -10_000_000
    hold_frames = max(1, int(config.activity_hold_seconds * fps))
    best_score = -1.0
    best_frame: np.ndarray | None = None
    count_motion_signal: list[float] = []
    previous_count_gray: np.ndarray | None = None
    mode = unloading_mode.strip().upper()
    count_zone = (
        config.conveyor_count_zone if mode == "CONVEYOR" else config.manual_count_zone
    )
    count_x1 = int(width * count_zone[0])
    count_y1 = int(height * count_zone[1])
    count_x2 = int(width * count_zone[2])
    count_y2 = int(height * count_zone[3])
    started = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index % config.motion_interval_frames == 0:
                roi = frame[y1:y2, x1:x2]
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (7, 7), 0)
                if previous_gray is not None:
                    difference = cv2.absdiff(previous_gray, gray)
                    motion_ratio = float(np.mean(difference > config.motion_pixel_threshold))
                previous_gray = gray

            count_roi = frame[count_y1:count_y2, count_x1:count_x2]
            count_gray = cv2.cvtColor(count_roi, cv2.COLOR_BGR2GRAY)
            count_gray = cv2.GaussianBlur(count_gray, (7, 7), 0)
            count_energy = (
                0.0
                if previous_count_gray is None
                else float(np.mean(cv2.absdiff(previous_count_gray, count_gray)))
            )
            count_motion_signal.append(count_energy)
            previous_count_gray = count_gray

            detection_sample = frame_index % config.detection_interval_frames == 0
            if detection_sample:
                result = detector.predict(
                    frame,
                    classes=[0, 2, 5, 7],
                    conf=config.detector_confidence,
                    iou=config.detector_iou,
                    imgsz=config.image_size,
                    device=config.device,
                    verbose=False,
                )[0]
                boxes = []
                person_count = 0
                vehicle_count = 0
                if result.boxes is not None:
                    for raw_box, raw_class, raw_confidence in zip(
                        result.boxes.xyxy.cpu().tolist(),
                        result.boxes.cls.cpu().tolist(),
                        result.boxes.conf.cpu().tolist(),
                    ):
                        class_id = int(raw_class)
                        label = "person" if class_id == 0 else detector.names[class_id]
                        left, top, right, bottom = (int(value) for value in raw_box)
                        boxes.append((left, top, right, bottom, label, float(raw_confidence)))
                        if class_id == 0:
                            person_count += 1
                        elif class_id in VEHICLE_CLASSES:
                            vehicle_count += 1
                person_samples.append(person_count)

            raw_active = (
                person_count >= config.minimum_persons
                and motion_ratio >= config.motion_ratio_threshold
            )
            if raw_active:
                last_raw_active = frame_index
            active = frame_index - last_raw_active <= hold_frames
            active_flags.append(active)

            if detection_sample:
                observations.append(
                    {
                        "frame": frame_index,
                        "timestamp_seconds": round(frame_index / fps, 3),
                        "person_count": person_count,
                        "vehicle_count": vehicle_count,
                        "motion_ratio": round(motion_ratio, 6),
                        "unloading_active": active,
                    }
                )

            score = person_count + motion_ratio
            if active and score > best_score:
                best_score = score
                best_frame = frame.copy()

            for left, top, right, bottom, label, confidence in boxes:
                color = (65, 220, 120) if label == "person" else (0, 190, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                cv2.putText(
                    frame, f"{label} {confidence:.2f}", (left, max(18, top - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA,
                )
            state_text = "UNLOADING ACTIVE" if active else "MONITORING"
            state_color = (65, 220, 120) if active else (0, 190, 255)
            cv2.rectangle(frame, (12, 12), (width - 12, 86), (8, 16, 12), -1)
            cv2.putText(
                frame, f"PADDY UNLOADING | {state_text}", (24, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, state_color, 2, cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Workers: {person_count}  Motion: {motion_ratio:.3f}  Mode: {unloading_mode}",
                (24, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 245, 239), 1, cv2.LINE_AA,
            )
            if (x1, y1, x2, y2) != (0, 0, width, height):
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 60), 2)
            if config.bag_count_enabled:
                cv2.rectangle(
                    frame, (count_x1, count_y1), (count_x2, count_y2), (220, 90, 220), 2
                )
                cv2.putText(
                    frame, "POC BAG COUNT ZONE", (count_x1, max(18, count_y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 90, 220), 2, cv2.LINE_AA,
                )
            writer.write(frame)

            frame_index += 1
            if progress_callback and (frame_index % 15 == 0 or frame_index == total_frames):
                progress_callback(
                    min(0.98, frame_index / max(total_frames, 1)),
                    f"Analyzing unloading frame {frame_index}/{total_frames}",
                )
    finally:
        capture.release()
        writer.release()

    elapsed = time.perf_counter() - started
    output_video = _transcode_for_browser(raw_video, browser_video)
    evidence_path = destination / "unloading_evidence.jpg"
    if best_frame is None:
        best_frame = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.imwrite(str(evidence_path), best_frame)

    active_frames = sum(active_flags)
    active_duration = active_frames / fps
    segments = _activity_segments(active_flags, fps)
    peak_workers = max(person_samples, default=0)
    average_workers = float(np.mean(person_samples)) if person_samples else 0.0
    minimum_event_gap = (
        config.conveyor_min_event_gap_seconds
        if mode == "CONVEYOR"
        else config.manual_min_event_gap_seconds
    )
    bag_event_frames, bag_motion_threshold = (
        _estimate_bag_cycles(
            count_motion_signal,
            fps,
            config.bag_peak_percentile,
            minimum_event_gap,
        )
        if config.bag_count_enabled
        else ([], 0.0)
    )
    count_confidence = "MEDIUM" if mode == "CONVEYOR" else "LOW"
    summary = {
        "input_video": str(source),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "unloading_mode": unloading_mode.strip().upper(),
        "video": {
            "fps": round(fps, 3),
            "total_frames": total_frames,
            "width": width,
            "height": height,
            "duration_seconds": round(total_frames / fps, 3),
        },
        "activity": {
            "unloading_detected": active_duration > 0,
            "active_duration_seconds": round(active_duration, 3),
            "active_ratio": round(active_frames / max(len(active_flags), 1), 6),
            "segments": segments,
        },
        "workforce": {
            "peak_workers": peak_workers,
            "average_workers": round(average_workers, 3),
            "samples": len(person_samples),
        },
        "vehicle_seen": any(item["vehicle_count"] > 0 for item in observations),
        "bag_count": {
            "vision_estimated_count": len(bag_event_frames),
            "method": "counting_zone_motion_cycles",
            "confidence_label": count_confidence,
            "requires_operator_verification": True,
            "event_timestamps_seconds": [round(frame / fps, 3) for frame in bag_event_frames],
            "motion_threshold": round(bag_motion_threshold, 6),
            "count_zone": [round(value, 4) for value in count_zone],
        },
        "processing": {
            "elapsed_seconds": round(elapsed, 3),
            "motion_threshold": config.motion_ratio_threshold,
            "detector_confidence": config.detector_confidence,
        },
        "observations": observations,
        "evidence_path": str(evidence_path),
        "output_video": str(output_video),
    }
    observations_path = destination / "unloading_observations.csv"
    summary_path = destination / "unloading_summary.json"
    summary["summary_json"] = str(summary_path)
    summary["observations_csv"] = str(observations_path)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with observations_path.open("w", newline="", encoding="utf-8") as handle:
        writer_csv = csv.DictWriter(
            handle,
            fieldnames=[
                "frame", "timestamp_seconds", "person_count", "vehicle_count",
                "motion_ratio", "unloading_active",
            ],
        )
        writer_csv.writeheader()
        writer_csv.writerows(observations)

    if progress_callback:
        progress_callback(1.0, "Paddy unloading analysis complete")
    return UnloadingAnalysisResult(
        input_video=str(source),
        output_video=str(output_video),
        summary_json=str(summary_path),
        observations_csv=str(observations_path),
        evidence_path=str(evidence_path),
        unloading_detected=active_duration > 0,
        active_duration_seconds=round(active_duration, 3),
        peak_workers=peak_workers,
        vision_estimated_bag_count=len(bag_event_frames),
        bag_count_confidence=count_confidence,
        elapsed_seconds=round(elapsed, 3),
    )

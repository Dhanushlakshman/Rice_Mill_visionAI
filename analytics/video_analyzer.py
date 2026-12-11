"""End-to-end video analytics for a single controlled entry lane."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
import logging
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable

from detection.plate_detector import PlateDetection, PlateDetector
from preprocessing.image_enhancement import enhance_plate
from preprocessing.plate_crop import crop_plate
from recognition.multi_frame_voting import MultiFrameVoter
from recognition.ocr_engine import OCRResult, PaddleOCREngine
from recognition.plate_validator import validate_indian_plate

LOGGER = logging.getLogger(__name__)
ProgressCallback = Callable[[float, str], None]


@dataclass(frozen=True)
class VideoAnalysisConfig:
    model_path: str = "models/plate_detector_v1_best.pt"
    detector_confidence: float = 0.08
    detector_iou: float = 0.45
    image_size: int = 640
    device: int | str = 0
    frame_stride: int = 3
    ocr_interval_frames: int = 12
    minimum_votes: int = 2
    crop_padding_ratio: float = 0.08
    roi_left_ratio: float = 0.0
    roi_right_ratio: float = 1.0
    roi_top_ratio: float = 0.40
    roi_bottom_ratio: float = 1.0
    roi_label: str = "CONTROLLED LANE"
    target_view: str = "ANY"
    min_plate_aspect_ratio: float = 1.6
    max_plate_aspect_ratio: float = 6.5
    min_box_area_ratio: float = 0.0003
    max_box_area_ratio: float = 0.08
    tracker_iou_threshold: float = 0.15
    tracker_max_age_frames: int = 36
    cross_track_merge: bool = False
    cross_track_similarity: float = 0.82
    cross_track_max_gap_seconds: float = 1.5
    ocr_model_name: str = "PP-OCRv5_mobile_rec"
    ocr_device: str = "cpu"
    ocr_minimum_confidence: float = 0.20
    ocr_cache_dir: str = "models/paddleocr"

    def __post_init__(self) -> None:
        if self.frame_stride <= 0 or self.ocr_interval_frames <= 0:
            raise ValueError("frame_stride and ocr_interval_frames must be positive")
        if not 0 <= self.roi_top_ratio < self.roi_bottom_ratio <= 1:
            raise ValueError("ROI ratios must satisfy 0 <= top < bottom <= 1")
        if not 0 <= self.roi_left_ratio < self.roi_right_ratio <= 1:
            raise ValueError("Horizontal ROI ratios must satisfy 0 <= left < right <= 1")
        if not 0 <= self.cross_track_similarity <= 1:
            raise ValueError("cross_track_similarity must be between zero and one")
        if self.cross_track_max_gap_seconds < 0:
            raise ValueError("cross_track_max_gap_seconds cannot be negative")


@dataclass(frozen=True)
class VideoAnalysisResult:
    input_video: str
    output_video: str
    summary_json: str
    observations_csv: str
    total_frames: int
    processed_frames: int
    candidate_detections: int
    ocr_observations: int
    valid_observations: int
    accepted_plates: tuple[str, ...]
    elapsed_seconds: float


@dataclass
class _Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    last_seen_frame: int
    best_detection_confidence: float = 0.0
    last_ocr_frame: int = -1_000_000
    observations: list[dict[str, Any]] = field(default_factory=list)
    best_crop_path: str | None = None


def _iou(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


class _SimplePlateTracker:
    """Small deterministic IoU tracker suitable for one slow controlled lane."""

    def __init__(self, iou_threshold: float, max_age_frames: int) -> None:
        self.iou_threshold = iou_threshold
        self.max_age_frames = max_age_frames
        self.tracks: dict[int, _Track] = {}
        self._next_id = 1

    def update(
        self,
        detections: list[PlateDetection],
        frame_index: int,
    ) -> list[tuple[_Track, PlateDetection]]:
        assignments: list[tuple[_Track, PlateDetection]] = []
        unused_tracks = set(self.tracks)
        for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
            matches = [
                (track_id, _iou(self.tracks[track_id].bbox, detection.bbox))
                for track_id in unused_tracks
            ]
            track_id, score = max(matches, key=lambda item: item[1], default=(-1, 0.0))
            if score < self.iou_threshold:
                track_id = self._next_id
                self._next_id += 1
                self.tracks[track_id] = _Track(track_id, detection.bbox, frame_index)
            else:
                unused_tracks.remove(track_id)
            track = self.tracks[track_id]
            track.bbox = detection.bbox
            track.last_seen_frame = frame_index
            track.best_detection_confidence = max(
                track.best_detection_confidence, detection.confidence
            )
            assignments.append((track, detection))

        stale = [
            track_id
            for track_id, track in self.tracks.items()
            if frame_index - track.last_seen_frame > self.max_age_frames
        ]
        for track_id in stale:
            # Preserve tracks that have OCR evidence for the final report.
            if not self.tracks[track_id].observations:
                del self.tracks[track_id]
        return assignments


def _is_plausible_plate(
    detection: PlateDetection,
    frame_width: int,
    frame_height: int,
    config: VideoAnalysisConfig,
) -> bool:
    left, top, right, bottom = detection.bbox
    width = max(0.0, right - left)
    height = max(0.0, bottom - top)
    if width < 35 or height < 12:
        return False
    aspect = width / height if height else 0.0
    area_ratio = (width * height) / (frame_width * frame_height)
    center_y_ratio = ((top + bottom) / 2.0) / frame_height
    center_x_ratio = ((left + right) / 2.0) / frame_width
    return (
        config.min_plate_aspect_ratio <= aspect <= config.max_plate_aspect_ratio
        and config.min_box_area_ratio <= area_ratio <= config.max_box_area_ratio
        and config.roi_top_ratio <= center_y_ratio <= config.roi_bottom_ratio
        and config.roi_left_ratio <= center_x_ratio <= config.roi_right_ratio
    )


def _merge_cross_track_consensus(
    vehicles: list[dict[str, Any]], config: VideoAnalysisConfig
) -> None:
    """Merge fragmented, nearby valid plate tracks in one configured lane."""

    if not config.cross_track_merge:
        return
    candidates = [
        item for item in vehicles if validate_indian_plate(item["final_plate"]).is_valid
    ]
    candidates.sort(key=lambda item: float(item["first_seen_seconds"]))
    consumed: set[int] = set()
    for anchor_index, anchor in enumerate(candidates):
        if anchor_index in consumed:
            continue
        group = [anchor]
        group_end = float(anchor["last_seen_seconds"])
        for candidate_index in range(anchor_index + 1, len(candidates)):
            if candidate_index in consumed:
                continue
            candidate = candidates[candidate_index]
            gap = float(candidate["first_seen_seconds"]) - group_end
            similarity = SequenceMatcher(
                None, anchor["final_plate"], candidate["final_plate"]
            ).ratio()
            if 0 <= gap <= config.cross_track_max_gap_seconds and similarity >= config.cross_track_similarity:
                group.append(candidate)
                consumed.add(candidate_index)
                group_end = max(group_end, float(candidate["last_seen_seconds"]))
        support = sum(max(1, int(item.get("vote_count", 0))) for item in group)
        if len(group) < 2 or support < config.minimum_votes:
            continue
        canonical = max(
            group,
            key=lambda item: (
                len(item["final_plate"]),
                float(item.get("mean_ocr_confidence", 0.0)),
            ),
        )
        canonical["accepted"] = True
        canonical["vote_count"] = support
        canonical["decision_method"] = "cross_track_valid_consensus"
        canonical["merged_track_ids"] = [item["track_id"] for item in group]
        for item in group:
            if item is not canonical:
                item["merged_into_track_id"] = canonical["track_id"]


def _select_video_variants(plate_image: Any) -> dict[str, Any]:
    variants = enhance_plate(plate_image)
    # Binary OCR was weakest in the baseline and adds latency; color + gray are
    # a better speed/quality trade-off for the one-day POC.
    return {name: variants[name] for name in ("color", "gray")}


def _fuzzy_support_count(anchor: str, observations: list[dict[str, Any]]) -> int:
    """Count readings that substantially support a format-valid anchor.

    This is deliberately used only after at least one reading passes the Indian
    format validator. It helps short POC clips where adjacent OCR frames omit one
    or two characters, while keeping the decision visibly marked for review.
    """

    return sum(
        SequenceMatcher(None, anchor, item["normalized_text"]).ratio() >= 0.58
        for item in observations
        if item.get("normalized_text")
    )


def _track_decision(
    track: _Track,
    voter: MultiFrameVoter,
    minimum_votes: int,
) -> dict[str, Any]:
    exact_vote = voter.result(track.track_id)
    if exact_vote and exact_vote.accepted:
        return {
            "plate": exact_vote.plate_text,
            "accepted": True,
            "support_count": exact_vote.observation_count,
            "confidence": exact_vote.mean_confidence,
            "method": "exact_valid_vote",
        }
    valid = [item for item in track.observations if item["valid_indian_plate"]]
    if valid:
        anchor = max(valid, key=lambda item: item["ocr_confidence"])
        support = _fuzzy_support_count(anchor["normalized_text"], track.observations)
        return {
            "plate": anchor["normalized_text"],
            "accepted": support >= minimum_votes,
            "support_count": support,
            "confidence": anchor["ocr_confidence"],
            "method": "valid_anchor_fuzzy_support",
        }
    if track.observations:
        best = max(track.observations, key=lambda item: item["ocr_confidence"])
        return {
            "plate": best["normalized_text"],
            "accepted": False,
            "support_count": 0,
            "confidence": best["ocr_confidence"],
            "method": "best_raw_reading",
        }
    return {"plate": "reading...", "accepted": False, "support_count": 0, "confidence": 0.0, "method": "none"}


def _draw_overlay(
    frame: Any,
    tracks: dict[int, _Track],
    frame_index: int,
    voter: MultiFrameVoter,
    minimum_votes: int,
) -> None:
    import cv2

    for track in tracks.values():
        if frame_index - track.last_seen_frame > 12:
            continue
        left, top, right, bottom = (int(value) for value in track.bbox)
        decision = _track_decision(track, voter, minimum_votes)
        label_text = decision["plate"]
        accepted = decision["accepted"]
        color = (40, 210, 90) if accepted else (0, 190, 255)
        overlay_text = f"ID {track.track_id} | {label_text}"
        (text_width, _), _ = cv2.getTextSize(
            overlay_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2
        )
        label_right = min(frame.shape[1] - 1, max(right, left + text_width + 8))
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, max(0, top - 28)), (label_right, top), color, -1)
        cv2.putText(
            frame,
            overlay_text,
            (left + 4, max(18, top - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (10, 10, 10),
            2,
            cv2.LINE_AA,
        )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "track_id", "frame", "timestamp_seconds", "detection_confidence",
        "ocr_text", "normalized_text", "ocr_confidence", "variant",
        "valid_indian_plate", "plate_format", "state_code", "crop_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def analyze_video(
    video_path: str | Path,
    output_dir: str | Path,
    config: VideoAnalysisConfig | None = None,
    progress_callback: ProgressCallback | None = None,
) -> VideoAnalysisResult:
    """Analyze a video and produce annotated video, events, CSV and JSON."""

    import cv2

    config = config or VideoAnalysisConfig()
    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    crop_dir = output_dir / "crops"
    crop_dir.mkdir(exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_width <= 0 or frame_height <= 0:
        capture.release()
        raise RuntimeError("Video reports invalid frame dimensions")

    raw_output_video = output_dir / "annotated_video_cv.mp4"
    output_video = output_dir / "annotated_video.mp4"
    writer = cv2.VideoWriter(
        str(raw_output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_video}")

    if progress_callback:
        progress_callback(0.01, "Loading YOLO plate detector")
    detector = PlateDetector(Path(config.model_path))
    if progress_callback:
        progress_callback(0.03, "Loading PaddleOCR model")
    ocr = PaddleOCREngine(
        model_name=config.ocr_model_name,
        device=config.ocr_device,
        minimum_confidence=config.ocr_minimum_confidence,
        cache_dir=config.ocr_cache_dir,
    )
    tracker = _SimplePlateTracker(config.tracker_iou_threshold, config.tracker_max_age_frames)
    voter = MultiFrameVoter(config.minimum_votes, require_valid_plate=True)

    observations: list[dict[str, Any]] = []
    candidate_count = 0
    ignored_by_roi_and_geometry_count = 0
    processed_frames = 0
    frame_index = 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % config.frame_stride == 0:
                raw_detections = detector.detect(
                    frame,
                    imgsz=config.image_size,
                    conf=config.detector_confidence,
                    iou=config.detector_iou,
                    device=config.device,
                    verbose=False,
                )
                detections = [
                    detection
                    for detection in raw_detections
                    if _is_plausible_plate(
                        detection, frame_width, frame_height, config
                    )
                ]
                ignored_by_roi_and_geometry_count += max(
                    0, len(raw_detections) - len(detections)
                )
                candidate_count += len(detections)
                processed_frames += 1
                assignments = tracker.update(detections, frame_index)

                for track, detection in assignments:
                    if frame_index - track.last_ocr_frame < config.ocr_interval_frames:
                        continue
                    track.last_ocr_frame = frame_index
                    try:
                        crop = crop_plate(
                            frame,
                            detection.bbox,
                            padding_ratio=config.crop_padding_ratio,
                        )
                        recognition = ocr.recognize_variants(
                            _select_video_variants(crop.image),
                            prefer_valid_indian_format=True,
                        )
                    except (ValueError, RuntimeError) as exc:
                        LOGGER.debug("Track %s OCR skipped: %s", track.track_id, exc)
                        continue
                    if recognition is None:
                        continue
                    validation = validate_indian_plate(recognition.text)
                    crop_path = crop_dir / f"track_{track.track_id:03d}_frame_{frame_index:05d}.jpg"
                    cv2.imwrite(str(crop_path), crop.image)
                    observation = {
                        "track_id": track.track_id,
                        "frame": frame_index,
                        "timestamp_seconds": round((frame_index - 1) / fps, 3),
                        "detection_confidence": round(detection.confidence, 6),
                        "ocr_text": recognition.text,
                        "normalized_text": recognition.normalized_text,
                        "ocr_confidence": round(recognition.confidence, 6),
                        "variant": recognition.variant,
                        "valid_indian_plate": validation.is_valid,
                        "plate_format": validation.format_name,
                        "state_code": validation.state_code,
                        "crop_path": str(crop_path),
                    }
                    observations.append(observation)
                    track.observations.append(observation)
                    if validation.is_valid:
                        voter.add(track.track_id, validation.normalized_text, recognition.confidence)
                    if (
                        track.best_crop_path is None
                        or recognition.confidence
                        >= max(item["ocr_confidence"] for item in track.observations)
                    ):
                        track.best_crop_path = str(crop_path)

            roi_left = int(frame_width * config.roi_left_ratio)
            roi_right = int(frame_width * config.roi_right_ratio)
            roi_top = int(frame_height * config.roi_top_ratio)
            roi_bottom = int(frame_height * config.roi_bottom_ratio)
            cv2.rectangle(frame, (roi_left, roi_top), (roi_right, roi_bottom), (80, 210, 255), 2)
            cv2.putText(
                frame,
                f"{config.roi_label} | VIEW: {config.target_view}",
                (max(10, roi_left + 6), max(24, roi_top - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (80, 210, 255),
                2,
                cv2.LINE_AA,
            )
            _draw_overlay(frame, tracker.tracks, frame_index, voter, config.minimum_votes)
            cv2.putText(
                frame,
                "RICE MILL VISION | DIRECTION-CALIBRATED ANPR",
                (18, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
            if progress_callback and (frame_index % 15 == 0 or frame_index == total_frames):
                progress_callback(
                    min(0.99, frame_index / max(total_frames, 1)),
                    f"Processing frame {frame_index}/{total_frames}",
                )
    finally:
        capture.release()
        writer.release()

    elapsed = time.perf_counter() - started
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        conversion = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(raw_output_video), "-an", "-c:v", "libx264",
                "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                str(output_video),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if conversion.returncode == 0 and output_video.is_file():
            raw_output_video.unlink(missing_ok=True)
        else:
            LOGGER.warning("FFmpeg conversion failed: %s", conversion.stderr.strip())
            output_video = raw_output_video
    else:
        output_video = raw_output_video
    vehicles: list[dict[str, Any]] = []
    accepted_plates: list[str] = []
    for track in tracker.tracks.values():
        if not track.observations:
            continue
        decision = _track_decision(track, voter, config.minimum_votes)
        final_text = decision["plate"]
        accepted = decision["accepted"]
        if accepted and final_text not in accepted_plates:
            accepted_plates.append(final_text)
        vehicles.append(
            {
                "track_id": track.track_id,
                "final_plate": final_text,
                "accepted": accepted,
                "vote_count": decision["support_count"],
                "mean_ocr_confidence": round(decision["confidence"], 6),
                "decision_method": decision["method"],
                "best_detection_confidence": round(track.best_detection_confidence, 6),
                "first_seen_seconds": track.observations[0]["timestamp_seconds"],
                "last_seen_seconds": track.observations[-1]["timestamp_seconds"],
                "best_crop_path": track.best_crop_path,
            }
        )

    _merge_cross_track_consensus(vehicles, config)
    accepted_plates = []
    for vehicle in vehicles:
        if vehicle.get("accepted") and vehicle["final_plate"] not in accepted_plates:
            accepted_plates.append(vehicle["final_plate"])

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "input_video": str(video_path),
        "output_video": str(output_video),
        "video": {
            "width": frame_width,
            "height": frame_height,
            "fps": fps,
            "total_frames": frame_index,
            "duration_seconds": round(frame_index / fps, 3),
        },
        "processing": {
            "processed_frames": processed_frames,
            "candidate_detections": candidate_count,
            "ignored_by_roi_and_geometry": ignored_by_roi_and_geometry_count,
            "ocr_observations": len(observations),
            "valid_observations": sum(bool(item["valid_indian_plate"]) for item in observations),
            "accepted_plates": accepted_plates,
            "elapsed_seconds": round(elapsed, 3),
            "effective_input_fps": round(frame_index / elapsed, 3) if elapsed else 0.0,
        },
        "configuration": asdict(config),
        "view_filter": {
            "method": "calibrated_plate_center_roi",
            "target_view": config.target_view,
            "roi_label": config.roi_label,
            "notice": "View filtering is camera-calibrated geometry, not a trained front/rear classifier.",
        },
        "vehicles": vehicles,
        "observations": observations,
        "poc_notice": "Results are diagnostic and require human confirmation.",
    }
    summary_path = output_dir / "summary.json"
    csv_path = output_dir / "observations.csv"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_csv(csv_path, observations)
    if progress_callback:
        progress_callback(1.0, "Analysis complete")

    return VideoAnalysisResult(
        input_video=str(video_path),
        output_video=str(output_video),
        summary_json=str(summary_path),
        observations_csv=str(csv_path),
        total_frames=frame_index,
        processed_frames=processed_frames,
        candidate_detections=candidate_count,
        ocr_observations=len(observations),
        valid_observations=sum(bool(item["valid_indian_plate"]) for item in observations),
        accepted_plates=tuple(accepted_plates),
        elapsed_seconds=elapsed,
    )

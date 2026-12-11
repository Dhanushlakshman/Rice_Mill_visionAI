"""Run gate-entry ANPR analytics on a video file."""

from __future__ import annotations

import argparse
from dataclasses import fields
import json
from pathlib import Path
import sys

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analytics.video_analyzer import VideoAnalysisConfig, analyze_video


def load_config(path: Path) -> VideoAnalysisConfig:
    with path.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    allowed = {item.name for item in fields(VideoAnalysisConfig)}
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"Unknown video analytics settings: {unknown}")
    return VideoAnalysisConfig(**values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "video",
        type=Path,
        nargs="?",
        default=PROJECT_ROOT / "videos" / "entry_video" / "short_video_plate_detection.mp4",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "video_analytics.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "video_analysis" / "latest",
    )
    args = parser.parse_args()

    def progress(value: float, message: str) -> None:
        print(f"[{value * 100:6.2f}%] {message}", flush=True)

    result = analyze_video(args.video, args.output_dir, load_config(args.config), progress)
    print(json.dumps(result.__dict__, indent=2, default=list))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

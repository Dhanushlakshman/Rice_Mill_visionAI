"""Run paddy unloading analytics from the command line."""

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

from analytics.unloading_analyzer import (  # noqa: E402
    UnloadingAnalysisConfig,
    analyze_unloading_video,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze a paddy unloading video")
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/paddy_unloading/latest"))
    parser.add_argument("--mode", choices=["MANUAL", "CONVEYOR", "OTHER"], default="MANUAL")
    parser.add_argument("--config", type=Path, default=Path("config/unloading_analytics.yaml"))
    args = parser.parse_args()

    values = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    allowed = {item.name for item in fields(UnloadingAnalysisConfig)}
    config = UnloadingAnalysisConfig(**{key: value for key, value in values.items() if key in allowed})

    def progress(value: float, message: str) -> None:
        print(f"[{value:6.1%}] {message}")

    result = analyze_unloading_video(args.video, args.output, config, args.mode, progress)
    print(json.dumps(result.__dict__, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run the conveyor bag counter from the command line."""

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

from analytics.conveyor_bag_counter import BagCounterConfig, count_conveyor_bags  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Count paddy bags on a fixed conveyor")
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/bag_counter/latest"))
    parser.add_argument("--config", type=Path, default=Path("config/bag_counter.yaml"))
    args = parser.parse_args()
    values = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    allowed = {item.name for item in fields(BagCounterConfig)}
    config = BagCounterConfig(**{key: value for key, value in values.items() if key in allowed})
    result = count_conveyor_bags(
        args.video, args.output, config,
        lambda value, message: print(f"[{value:6.1%}] {message}"),
    )
    print(json.dumps(result.__dict__, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

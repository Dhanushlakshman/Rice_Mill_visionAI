"""Fine-tune and evaluate the initial number-plate detector."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.plate_detector import PlateDetector


def _metric_value(metrics: Any, name: str) -> float | None:
    value = getattr(metrics.box, name, None)
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "training.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    with args.config.open("r", encoding="utf-8") as handle:
        config: dict[str, Any] = yaml.safe_load(handle)

    data_path = Path(config["data"])
    if not data_path.is_file():
        logging.error("Prepared YOLO data configuration is missing: %s", data_path)
        return 1

    model = PlateDetector(config.pop("model"))
    try:
        model.train(**config)
        run_dir = Path(config["project"]) / config["name"]
        best_weights = run_dir / "weights" / "best.pt"
        if not best_weights.is_file():
            raise FileNotFoundError(f"Training did not create {best_weights}")
        trained = PlateDetector(best_weights)
        metrics = trained.validate(
            data=str(data_path),
            split="test",
            imgsz=config["imgsz"],
            batch=1,
            device=config["device"],
            workers=0,
            project=str(run_dir),
            name="test_evaluation",
            exist_ok=True,
            plots=True,
        )
    except (RuntimeError, OSError, ValueError) as exc:
        logging.exception("Training failed: %s", exc)
        return 1

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "training_config": config,
        "best_weights": str(best_weights),
        "test_metrics": {
            "precision": _metric_value(metrics, "mp"),
            "recall": _metric_value(metrics, "mr"),
            "map50": _metric_value(metrics, "map50"),
            "map50_95": _metric_value(metrics, "map"),
        },
        "warning": "Proof-of-concept only: the test split contains four images.",
    }
    summary_path = run_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

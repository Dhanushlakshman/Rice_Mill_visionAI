"""Create organized, normalized detection and OCR datasets after source validation."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dataset_converter import prepare_dataset
from dataset.dataset_inspector import inspect_dataset, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "datasets.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        _, validation = inspect_dataset(args.config)
        blocking = [issue for issue in validation.issues if issue.severity == "error"]
        if blocking:
            raise ValueError(f"Source audit has {len(blocking)} blocking error(s); preparation stopped")
        config = load_config(args.config)
        summary = prepare_dataset(config)
    except (FileNotFoundError, FileExistsError, ValueError, OSError) as exc:
        logging.getLogger(__name__).error("Dataset preparation failed: %s", exc)
        return 1
    print(f"Prepared dataset: {summary['prepared_root']}")
    print(f"Status: {summary['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

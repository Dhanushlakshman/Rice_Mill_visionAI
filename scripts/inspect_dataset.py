"""Run the complete Phase 1 inventory and validation audit."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dataset_inspector import inspect_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "datasets.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        output_dir, result = inspect_dataset(args.config)
    except (FileNotFoundError, ValueError, OSError) as exc:
        logging.getLogger(__name__).error("Dataset audit failed: %s", exc)
        return 1
    print(f"Audit written to: {output_dir}")
    print(f"Validation issues: {len(result.issues)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

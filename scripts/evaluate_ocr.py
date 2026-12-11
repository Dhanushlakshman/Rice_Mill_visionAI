"""Evaluate the configured OCR pipeline against the prepared OCR manifest."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.image_enhancement import enhance_plate
from recognition.ocr_engine import PaddleOCREngine
from recognition.plate_validator import normalize_plate_text, validate_indian_plate


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("D:/vehicle_data/manifests/ocr_manifest.csv"),
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "inference.yaml")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "ocr_evaluation",
    )
    args = parser.parse_args()

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for OCR evaluation") from exc

    config = _load_yaml(args.config)
    ocr_config = config.get("ocr", {})
    engine = PaddleOCREngine(
        model_name=ocr_config.get("model_name", "PP-OCRv5_mobile_rec"),
        device=ocr_config.get("device", "cpu"),
        minimum_confidence=float(ocr_config.get("minimum_confidence", 0.25)),
        cache_dir=ocr_config.get("cache_dir"),
    )
    with args.manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    results: list[dict[str, Any]] = []
    total_characters = 0
    total_edits = 0
    for row in rows:
        image_path = Path(row["output_image"])
        image = cv2.imread(str(image_path))
        if image is None:
            prediction = None
        else:
            variants = enhance_plate(image, **config.get("enhancement", {}))
            prediction = engine.recognize_variants(variants, prefer_valid_indian_format=True)
        expected = normalize_plate_text(row["text"])
        predicted = prediction.normalized_text if prediction else ""
        edits = _edit_distance(expected, predicted)
        total_characters += len(expected)
        total_edits += edits
        results.append(
            {
                "split": row["split"],
                "image": str(image_path),
                "expected": expected,
                "predicted": predicted,
                "exact_match": expected == predicted,
                "edit_distance": edits,
                "confidence": round(prediction.confidence, 6) if prediction else None,
                "variant": prediction.variant if prediction else None,
                "predicted_format_valid": validate_indian_plate(predicted).is_valid,
                "ground_truth_format_valid": validate_indian_plate(expected).is_valid,
            }
        )

    count = len(results)
    exact = sum(bool(row["exact_match"]) for row in results)
    predicted_valid = sum(bool(row["predicted_format_valid"]) for row in results)
    summary = {
        "images": count,
        "exact_matches": exact,
        "exact_match_accuracy": exact / count if count else 0.0,
        "character_error_rate": total_edits / total_characters if total_characters else 0.0,
        "format_valid_predictions": predicted_valid,
        "format_valid_prediction_rate": predicted_valid / count if count else 0.0,
        "warning": "The OCR dataset is very small; these are diagnostic, not production metrics.",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "ocr_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys() if results else [])
        if results:
            writer.writeheader()
            writer.writerows(results)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

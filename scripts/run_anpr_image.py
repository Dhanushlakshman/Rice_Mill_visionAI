"""Run the proof-of-concept ANPR pipeline on one image."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.plate_detector import PlateDetector
from preprocessing.image_enhancement import enhance_plate
from preprocessing.plate_crop import crop_plate
from recognition.ocr_engine import PaddleOCREngine
from recognition.plate_validator import validate_indian_plate

LOGGER = logging.getLogger("run_anpr_image")


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "inference.yaml")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--annotated-image", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required to run image inference") from exc

    config = _load_config(args.config)
    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")

    detector = PlateDetector(config["model"])
    detections = detector.detect(
        image,
        imgsz=int(config.get("imgsz", 640)),
        conf=float(config.get("confidence", 0.25)),
        iou=float(config.get("iou", 0.45)),
        device=config.get("device", 0),
        verbose=False,
    )
    ocr_config = config.get("ocr", {})
    ocr = PaddleOCREngine(
        model_name=ocr_config.get("model_name", "PP-OCRv5_mobile_rec"),
        device=ocr_config.get("device", "cpu"),
        minimum_confidence=float(ocr_config.get("minimum_confidence", 0.25)),
        cache_dir=ocr_config.get("cache_dir"),
    )

    output: list[dict[str, Any]] = []
    for detection in detections:
        try:
            crop = crop_plate(image, detection.bbox, **config.get("plate_crop", {}))
            variants = enhance_plate(crop.image, **config.get("enhancement", {}))
            recognition = ocr.recognize_variants(
                variants,
                prefer_valid_indian_format=bool(
                    config.get("validation", {}).get("require_valid_indian_format", True)
                ),
            )
        except ValueError as exc:
            LOGGER.warning("Skipping invalid plate crop %s: %s", detection.bbox, exc)
            continue
        validation = validate_indian_plate(recognition.text if recognition else "")
        output.append(
            {
                "bbox": [round(value, 2) for value in detection.bbox],
                "detection_confidence": round(detection.confidence, 6),
                "ocr_text": recognition.text if recognition else None,
                "normalized_text": validation.normalized_text or None,
                "ocr_confidence": round(recognition.confidence, 6) if recognition else None,
                "ocr_variant": recognition.variant if recognition else None,
                "valid_indian_plate": validation.is_valid,
                "plate_format": validation.format_name,
                "state_code": validation.state_code,
            }
        )

        if args.annotated_image:
            left, top, right, bottom = (int(value) for value in detection.bbox)
            label = validation.normalized_text or "plate"
            cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(image, label, (left, max(20, top - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    document = {"image": str(args.image.resolve()), "detections": output}
    rendered = json.dumps(document, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if args.annotated_image:
        args.annotated_image.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.annotated_image), image):
            raise OSError(f"Could not write annotated image: {args.annotated_image}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

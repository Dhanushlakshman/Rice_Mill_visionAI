"""Prepare validated detection and OCR datasets as derived artifacts."""

from __future__ import annotations

import csv
import json
import logging
import math
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml
from PIL import Image, ImageOps

from .annotation_parser import PascalVocAnnotation, parse_pascal_voc
from .dataset_splitter import SplitRatios, assert_no_group_leakage, assign_grouped_splits


LOGGER = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _copy_immutable(source: Path, destination: Path) -> str:
    """Copy a source file, refusing to replace a different existing file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if _sha256(source) != _sha256(destination):
            raise FileExistsError(f"Refusing to overwrite different file: {destination}")
        return "reused"
    shutil.copy2(source, destination)
    return "copied"


def _find_images(directory: Path) -> dict[str, Path]:
    images: dict[str, Path] = {}
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            key = path.name.casefold()
            if key in images:
                raise ValueError(f"Duplicate image basename in {directory}: {path.name}")
            images[key] = path
    return images


def _load_oriented_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _mapping_by_name(config: Mapping[str, Any], name: str) -> Mapping[str, str]:
    matches = [item for item in config["datasets"] if item["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one dataset mapping named {name!r}")
    return matches[0]


def _copy_sources(config: Mapping[str, Any], prepared_root: Path) -> list[dict[str, str]]:
    source_root = Path(config["dataset_root"])
    source_rows: list[dict[str, str]] = []
    recorded_sources: set[Path] = set()
    mappings = {
        "plate_detection": ("raw/plate_detection/images", "annotations/plate_detection"),
        "plate_detection_with_ocr": ("raw/ocr/images", "annotations/ocr"),
    }
    for dataset_name, (image_destination, annotation_destination) in mappings.items():
        mapping = _mapping_by_name(config, dataset_name)
        for kind, source_relative, destination_relative, extensions in (
            ("image", mapping["images"], image_destination, IMAGE_EXTENSIONS),
            ("annotation", mapping["annotations"], annotation_destination, {".xml"}),
        ):
            source_directory = source_root / source_relative
            for source in sorted(path for path in source_directory.rglob("*") if path.is_file() and path.suffix.lower() in extensions):
                destination = prepared_root / destination_relative / source.name
                action = _copy_immutable(source, destination)
                source_rows.append({
                    "dataset": dataset_name,
                    "kind": kind,
                    "source_path": str(source),
                    "destination_path": str(destination),
                    "sha256": _sha256(source),
                    "action": action,
                })
                recorded_sources.add(source.resolve())

    for source_folder in config["source_folders"]:
        for source in sorted(path for path in (source_root / source_folder).rglob("*") if path.is_file()):
            if source.resolve() not in recorded_sources:
                source_rows.append({
                    "dataset": "not_dataset_content",
                    "kind": "other",
                    "source_path": str(source),
                    "destination_path": "",
                    "sha256": _sha256(source),
                    "action": "excluded_non_dataset_file",
                })
                recorded_sources.add(source.resolve())

    for archive_value in config.get("archive_sources", []):
        source = Path(archive_value)
        if source.is_file():
            destination = prepared_root / "archives" / source.name
            action = _copy_immutable(source, destination)
            source_rows.append({
                "dataset": "source_archive",
                "kind": "archive",
                "source_path": str(source),
                "destination_path": str(destination),
                "sha256": _sha256(source),
                "action": action,
            })
    return source_rows


def _copy_audit_reports(config: Mapping[str, Any], prepared_root: Path) -> None:
    source_directory = Path(config["audit_report_source"])
    if not source_directory.is_dir():
        raise FileNotFoundError(f"Audit report directory does not exist: {source_directory}")
    destination_directory = prepared_root / "reports" / "dataset_audit"
    destination_directory.mkdir(parents=True, exist_ok=True)
    for source in source_directory.iterdir():
        if source.is_file():
            shutil.copy2(source, destination_directory / source.name)


def _annotation_pairs(source_root: Path, mapping: Mapping[str, str]) -> list[tuple[Path, Path, PascalVocAnnotation]]:
    images = _find_images(source_root / mapping["images"])
    pairs: list[tuple[Path, Path, PascalVocAnnotation]] = []
    for annotation_path in sorted((source_root / mapping["annotations"]).rglob("*.xml")):
        annotation = parse_pascal_voc(annotation_path)
        image_path = images.get(Path(annotation.filename).name.casefold())
        if image_path is None:
            raise FileNotFoundError(f"No image for {annotation_path}: {annotation.filename}")
        pairs.append((image_path, annotation_path, annotation))
    return pairs


def _split_settings(config: Mapping[str, Any]) -> tuple[SplitRatios, int]:
    split = config.get("split", {})
    ratios = SplitRatios(
        train=float(split.get("train", 0.70)),
        val=float(split.get("val", 0.15)),
        test=float(split.get("test", 0.15)),
    )
    return ratios, int(split.get("seed", 42))


def _prepare_detection(config: Mapping[str, Any], prepared_root: Path) -> list[dict[str, Any]]:
    source_root = Path(config["dataset_root"])
    mapping = _mapping_by_name(config, "plate_detection")
    pairs = _annotation_pairs(source_root, mapping)
    ratios, seed = _split_settings(config)
    assignments = assign_grouped_splits({image.name: 1 for image, _, _ in pairs}, ratios, seed)
    rows: list[dict[str, Any]] = []
    for item_number, (image_path, annotation_path, annotation) in enumerate(pairs, start=1):
        group_id = image_path.name
        split = assignments[group_id]
        output_stem = f"plate_{item_number:05d}"
        output_image = prepared_root / "processed" / "plate_detection" / "images" / split / f"{output_stem}.jpg"
        output_label = prepared_root / "processed" / "plate_detection" / "labels" / split / f"{output_stem}.txt"
        output_image.parent.mkdir(parents=True, exist_ok=True)
        output_label.parent.mkdir(parents=True, exist_ok=True)
        image = _load_oriented_rgb(image_path)
        if image.size != (annotation.width, annotation.height):
            raise ValueError(f"Oriented image size does not match XML for {image_path}: {image.size} != {(annotation.width, annotation.height)}")
        image.save(output_image, "JPEG", quality=95)
        label_lines: list[str] = []
        for obj in annotation.objects:
            if obj.name != "number_plate":
                raise ValueError(f"Unexpected class {obj.name!r} in {annotation_path}")
            box = obj.bbox
            center_x = ((box.xmin + box.xmax) / 2.0) / annotation.width
            center_y = ((box.ymin + box.ymax) / 2.0) / annotation.height
            width = (box.xmax - box.xmin) / annotation.width
            height = (box.ymax - box.ymin) / annotation.height
            values = (center_x, center_y, width, height)
            if not all(0.0 < value <= 1.0 for value in values):
                raise ValueError(f"Invalid normalized box in {annotation_path}: {values}")
            label_lines.append("0 " + " ".join(f"{value:.8f}" for value in values))
        output_label.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
        rows.append({
            "dataset": "plate_detection",
            "group_id": group_id,
            "split": split,
            "source_image": str(image_path),
            "source_annotation": str(annotation_path),
            "output_image": str(output_image),
            "output_label": str(output_label),
            "object_count": len(annotation.objects),
        })
    assert_no_group_leakage(rows)
    dataset_yaml = {
        "path": str((prepared_root / "processed" / "plate_detection").resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "number_plate"},
    }
    (prepared_root / "processed" / "plate_detection" / "data.yaml").write_text(
        yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8"
    )
    return rows


def _prepare_ocr(config: Mapping[str, Any], prepared_root: Path) -> list[dict[str, Any]]:
    source_root = Path(config["dataset_root"])
    mapping = _mapping_by_name(config, "plate_detection_with_ocr")
    pairs = _annotation_pairs(source_root, mapping)
    ratios, seed = _split_settings(config)
    assignments = assign_grouped_splits(
        {image.name: len(annotation.objects) for image, _, annotation in pairs}, ratios, seed
    )
    rows: list[dict[str, Any]] = []
    crop_number = 0
    for image_path, annotation_path, annotation in pairs:
        group_id = image_path.name
        split = assignments[group_id]
        image = _load_oriented_rgb(image_path)
        if image.size != (annotation.width, annotation.height):
            raise ValueError(f"Oriented image size does not match XML for {image_path}: {image.size} != {(annotation.width, annotation.height)}")
        for object_index, obj in enumerate(annotation.objects, start=1):
            text = obj.attributes.get("number_plate_text", "")
            if not text:
                raise ValueError(f"Missing OCR text in {annotation_path}, object {object_index}")
            crop_number += 1
            box = (
                max(0, math.floor(obj.bbox.xmin)),
                max(0, math.floor(obj.bbox.ymin)),
                min(annotation.width, math.ceil(obj.bbox.xmax)),
                min(annotation.height, math.ceil(obj.bbox.ymax)),
            )
            crop = image.crop(box)
            output_image = prepared_root / "processed" / "ocr" / "images" / split / f"ocr_{crop_number:05d}.jpg"
            output_image.parent.mkdir(parents=True, exist_ok=True)
            crop.save(output_image, "JPEG", quality=95)
            rows.append({
                "dataset": "ocr",
                "group_id": group_id,
                "split": split,
                "source_image": str(image_path),
                "source_annotation": str(annotation_path),
                "object_index": object_index,
                "bbox": ",".join(str(value) for value in box),
                "output_image": str(output_image),
                "text": text,
                "crop_width": crop.width,
                "crop_height": crop.height,
            })
    assert_no_group_leakage(rows)
    for split in ("train", "val", "test"):
        lines = [
            f"{Path(row['output_image']).relative_to(prepared_root / 'processed' / 'ocr').as_posix()}\t{row['text']}"
            for row in rows if row["split"] == split
        ]
        (prepared_root / "processed" / "ocr" / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def _validate_prepared(prepared_root: Path, detection_rows: list[dict[str, Any]], ocr_rows: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    for row in detection_rows:
        image_path = Path(row["output_image"])
        label_path = Path(row["output_label"])
        if not image_path.is_file() or not label_path.is_file():
            errors.append(f"Missing detection output for {row['group_id']}")
            continue
        with Image.open(image_path) as image:
            image.verify()
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            parts = line.split()
            if len(parts) != 5 or parts[0] != "0":
                errors.append(f"Invalid YOLO label {label_path}:{line_number}")
                continue
            try:
                values = [float(value) for value in parts[1:]]
            except ValueError:
                errors.append(f"Non-numeric YOLO label {label_path}:{line_number}")
                continue
            if not all(0.0 < value <= 1.0 for value in values):
                errors.append(f"Out-of-range YOLO label {label_path}:{line_number}")
    for row in ocr_rows:
        image_path = Path(row["output_image"])
        if not image_path.is_file() or not row["text"]:
            errors.append(f"Invalid OCR output for {row['group_id']} object {row['object_index']}")
            continue
        with Image.open(image_path) as image:
            image.verify()
    try:
        assert_no_group_leakage(detection_rows)
        assert_no_group_leakage(ocr_rows)
    except ValueError as exc:
        errors.append(str(exc))
    return errors


def prepare_dataset(config: Mapping[str, Any]) -> dict[str, Any]:
    prepared_root = Path(config["prepared_root"])
    for relative in (
        "archives", "raw", "annotations", "processed/plate_detection", "processed/ocr", "manifests", "reports/dataset_audit"
    ):
        (prepared_root / relative).mkdir(parents=True, exist_ok=True)

    source_rows = _copy_sources(config, prepared_root)
    detection_rows = _prepare_detection(config, prepared_root)
    ocr_rows = _prepare_ocr(config, prepared_root)
    errors = _validate_prepared(prepared_root, detection_rows, ocr_rows)
    _copy_audit_reports(config, prepared_root)

    _write_csv(prepared_root / "manifests" / "source_manifest.csv", source_rows,
               ["dataset", "kind", "source_path", "destination_path", "sha256", "action"])
    _write_csv(prepared_root / "manifests" / "plate_detection_manifest.csv", detection_rows,
               ["dataset", "group_id", "split", "source_image", "source_annotation", "output_image", "output_label", "object_count"])
    _write_csv(prepared_root / "manifests" / "ocr_manifest.csv", ocr_rows,
               ["dataset", "group_id", "split", "source_image", "source_annotation", "object_index", "bbox", "output_image", "text", "crop_width", "crop_height"])

    summary = {
        "status": "passed" if not errors else "failed",
        "prepared_root": str(prepared_root),
        "source_files_recorded": len(source_rows),
        "detection": {
            "images": len(detection_rows),
            "objects": sum(int(row["object_count"]) for row in detection_rows),
            "splits": dict(Counter(row["split"] for row in detection_rows)),
        },
        "ocr": {
            "crops": len(ocr_rows),
            "source_images": len({row["group_id"] for row in ocr_rows}),
            "splits": dict(Counter(row["split"] for row in ocr_rows)),
        },
        "validation_errors": errors,
        "limitations": [
            "No vehicle or recording-session IDs exist in the source metadata; detection splits are grouped at source-image level.",
            "OCR crops from the same source image are kept in one split.",
            "The source OCR value KL34F is preserved and remains flagged for human review.",
        ],
    }
    (prepared_root / "manifests" / "preparation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_lines = [
        "# Dataset Preparation Report",
        "",
        f"- Status: **{summary['status'].upper()}**",
        f"- Detection images/objects: **{summary['detection']['images']} / {summary['detection']['objects']}**",
        f"- Detection split: **{summary['detection']['splits']}**",
        f"- OCR source images/crops: **{summary['ocr']['source_images']} / {summary['ocr']['crops']}**",
        f"- OCR crop split: **{summary['ocr']['splits']}**",
        f"- Post-preparation errors: **{len(errors)}**",
        "",
        "Source files were copied with SHA-256 records. Processed images are EXIF-transposed before YOLO conversion or OCR cropping. OCR text is unchanged.",
        "",
        "## Leakage controls and limitations",
        "",
        *[f"- {item}" for item in summary["limitations"]],
        "",
    ]
    (prepared_root / "reports" / "dataset_preparation_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    if errors:
        raise ValueError(f"Prepared dataset validation failed with {len(errors)} error(s)")
    return summary

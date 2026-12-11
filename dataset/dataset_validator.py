"""Cross-file validation for detection and OCR source datasets."""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .annotation_parser import AnnotationParseError, parse_pascal_voc
from .dataset_inventory import InventoryRecord


OCR_ALLOWED = re.compile(r"^[A-Z0-9 -]+$")
INDIAN_PRIVATE_FORMATS = (
    re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{1,4}$"),
    re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$"),
)


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    dataset: str
    path: str
    detail: str


@dataclass(frozen=True)
class RelationshipRecord:
    dataset: str
    annotation_path: str
    declared_image_filename: str
    matched_image_path: str
    match_status: str
    annotation_format: str
    object_count: int
    classes: str
    ocr_texts: str


@dataclass
class ValidationResult:
    issues: list[ValidationIssue]
    relationships: list[RelationshipRecord]
    classes: Counter[str]
    ocr_labels: Counter[str]
    dataset_counts: dict[str, dict[str, int]]


def _issue(severity: str, code: str, dataset: str, path: Path | str, detail: str) -> ValidationIssue:
    return ValidationIssue(severity, code, dataset, str(path), detail)


def _looks_like_supported_indian_plate(text: str) -> bool:
    """Conservative audit heuristic, not the production format validator."""
    compact = re.sub(r"[ -]", "", text.upper())
    return any(pattern.fullmatch(compact) for pattern in INDIAN_PRIVATE_FORMATS)


def _write_dataclass_csv(rows: Iterable[object], output_path: Path, fieldnames: list[str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def validate_datasets(
    dataset_root: Path,
    dataset_mappings: Iterable[Mapping[str, str]],
    inventory: Iterable[InventoryRecord],
) -> ValidationResult:
    dataset_root = Path(dataset_root)
    inventory = list(inventory)
    issues: list[ValidationIssue] = []
    relationships: list[RelationshipRecord] = []
    classes: Counter[str] = Counter()
    ocr_labels: Counter[str] = Counter()
    dataset_counts: dict[str, dict[str, int]] = {}

    for record in inventory:
        if record.file_kind == "image" and record.integrity_status != "valid":
            issues.append(_issue("error", "corrupt_image", record.source_folder, record.absolute_path, record.error))
        if record.file_kind == "annotation" and record.annotation_format != "pascal_voc_xml":
            issues.append(_issue("error", "unsupported_or_invalid_annotation", record.source_folder, record.absolute_path, record.annotation_format))

    hashes: dict[tuple[str, str], list[InventoryRecord]] = defaultdict(list)
    for record in inventory:
        if record.sha256 and record.file_kind in {"image", "annotation"}:
            hashes[(record.file_kind, record.sha256)].append(record)
    for (kind, _), duplicates in hashes.items():
        if len(duplicates) > 1:
            paths = "; ".join(item.absolute_path for item in duplicates)
            issues.append(_issue("warning", f"duplicate_{kind}_content", "all", duplicates[0].absolute_path, paths))

    inventory_by_path = {Path(record.absolute_path).resolve(): record for record in inventory}
    for mapping in dataset_mappings:
        name = mapping["name"]
        image_dir = dataset_root / mapping["images"]
        annotation_dir = dataset_root / mapping["annotations"]
        image_paths = sorted(path for path in image_dir.rglob("*") if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}) if image_dir.is_dir() else []
        annotation_paths = sorted(annotation_dir.rglob("*.xml")) if annotation_dir.is_dir() else []
        dataset_counts[name] = {"images": len(image_paths), "annotations": len(annotation_paths), "objects": 0, "ocr_labels": 0}

        if not image_dir.is_dir():
            issues.append(_issue("error", "missing_image_directory", name, image_dir, "Configured image directory does not exist"))
        if not annotation_dir.is_dir():
            issues.append(_issue("error", "missing_annotation_directory", name, annotation_dir, "Configured annotation directory does not exist"))

        images_by_name: dict[str, list[Path]] = defaultdict(list)
        for image_path in image_paths:
            images_by_name[image_path.name.casefold()].append(image_path)
        used_images: set[Path] = set()

        for annotation_path in annotation_paths:
            try:
                annotation = parse_pascal_voc(annotation_path)
            except AnnotationParseError as exc:
                issues.append(_issue("error", "annotation_parse_error", name, annotation_path, str(exc)))
                relationships.append(RelationshipRecord(name, str(annotation_path), "", "", "parse_error", "pascal_voc_xml", 0, "", ""))
                continue

            matches = images_by_name.get(Path(annotation.filename).name.casefold(), [])
            if not matches:
                match_status = "missing_image"
                matched_path = ""
                issues.append(_issue("error", "missing_image", name, annotation_path, f"Declared image {annotation.filename!r} was not found"))
            elif len(matches) > 1:
                match_status = "ambiguous_image"
                matched_path = "; ".join(str(path) for path in matches)
                issues.append(_issue("error", "ambiguous_image", name, annotation_path, matched_path))
            else:
                match_status = "matched"
                matched_path = str(matches[0])
                used_images.add(matches[0])
                record = inventory_by_path.get(matches[0].resolve())
                if record and record.image_width is not None and (record.image_width != annotation.width or record.image_height != annotation.height):
                    if record.display_width == annotation.width and record.display_height == annotation.height:
                        issues.append(_issue("warning", "exif_orientation_required", name, annotation_path, f"XML={annotation.width}x{annotation.height}; raw image={record.image_width}x{record.image_height}; EXIF orientation={record.exif_orientation}; display image={record.display_width}x{record.display_height}"))
                    else:
                        issues.append(_issue("error", "dimension_mismatch", name, annotation_path, f"XML={annotation.width}x{annotation.height}, raw image={record.image_width}x{record.image_height}, display image={record.display_width}x{record.display_height}"))

            object_classes: list[str] = []
            texts: list[str] = []
            dataset_counts[name]["objects"] += len(annotation.objects)
            if not annotation.objects:
                issues.append(_issue("warning", "empty_annotation", name, annotation_path, "No <object> entries"))
            for index, obj in enumerate(annotation.objects, start=1):
                classes[obj.name] += 1
                object_classes.append(obj.name)
                box = obj.bbox
                if not box.is_finite:
                    issues.append(_issue("error", "non_finite_bbox", name, annotation_path, f"Object {index}: {box}"))
                elif box.xmin >= box.xmax or box.ymin >= box.ymax:
                    issues.append(_issue("error", "invalid_bbox_order", name, annotation_path, f"Object {index}: {box}"))
                elif box.xmin < 0 or box.ymin < 0 or box.xmax > annotation.width or box.ymax > annotation.height:
                    issues.append(_issue("error", "bbox_out_of_bounds", name, annotation_path, f"Object {index}: {box}, image={annotation.width}x{annotation.height}"))

                if mapping.get("type") == "ocr":
                    text = obj.attributes.get("number_plate_text", "")
                    texts.append(text)
                    if not text:
                        issues.append(_issue("error", "missing_ocr_text", name, annotation_path, f"Object {index} has no number_plate_text"))
                    else:
                        dataset_counts[name]["ocr_labels"] += 1
                        ocr_labels[text] += 1
                        if not OCR_ALLOWED.fullmatch(text.upper()):
                            issues.append(_issue("warning", "invalid_ocr_characters", name, annotation_path, f"Object {index}: {text!r}"))
                        elif not _looks_like_supported_indian_plate(text):
                            issues.append(_issue("warning", "ocr_format_suspect", name, annotation_path, f"Object {index}: {text!r}; retained unchanged"))

            relationships.append(
                RelationshipRecord(
                    dataset=name,
                    annotation_path=str(annotation_path),
                    declared_image_filename=annotation.filename,
                    matched_image_path=matched_path,
                    match_status=match_status,
                    annotation_format="pascal_voc_xml",
                    object_count=len(annotation.objects),
                    classes="|".join(sorted(set(object_classes))),
                    ocr_texts="|".join(texts),
                )
            )

        for orphan in sorted(set(image_paths) - used_images):
            issues.append(_issue("warning", "missing_annotation", name, orphan, "No XML declares this image filename"))

    return ValidationResult(issues, relationships, classes, ocr_labels, dataset_counts)


def write_validation_outputs(result: ValidationResult, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    _write_dataclass_csv(result.relationships, output_dir / "dataset_relationships.csv", list(RelationshipRecord.__dataclass_fields__))
    _write_dataclass_csv(result.issues, output_dir / "dataset_issues.csv", list(ValidationIssue.__dataclass_fields__))

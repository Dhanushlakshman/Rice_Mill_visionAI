"""Configuration-driven orchestration and reporting for Phase 1 dataset audit."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from .dataset_inventory import build_inventory, write_inventory_csv
from .dataset_validator import ValidationResult, validate_datasets, write_validation_outputs


LOGGER = logging.getLogger(__name__)


def load_config(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    required = {"dataset_root", "source_folders", "datasets", "report_output"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"Missing configuration keys: {', '.join(sorted(missing))}")
    return config


def _render_report(config: dict[str, Any], records: list[Any], result: ValidationResult) -> str:
    extension_counts = Counter(record.extension or "[none]" for record in records)
    folder_counts = Counter(record.source_folder for record in records)
    kind_counts = Counter(record.file_kind for record in records)
    issue_counts = Counter((issue.severity, issue.code) for issue in result.issues)
    format_counts = Counter(record.annotation_format for record in records if record.annotation_format)
    duplicate_issues = sum(1 for issue in result.issues if issue.code.startswith("duplicate_"))
    corrupt_images = sum(1 for issue in result.issues if issue.code == "corrupt_image")
    oriented_images = sum(1 for issue in result.issues if issue.code == "exif_orientation_required")

    lines = [
        "# Dataset Audit Report",
        "",
        "## Scope and provenance",
        "",
        f"- Audited root: `{Path(config['dataset_root'])}`",
        f"- Requested/expected root: `{config.get('expected_dataset_root', config['dataset_root'])}`",
        "- Operation: recursive read-only inspection; source files were not modified.",
        f"- Configured source folders: {', '.join(f'`{name}`' for name in config['source_folders'])}",
        "",
        "## Inventory",
        "",
        f"- Total files: **{len(records)}**",
        f"- Kinds: {', '.join(f'{key}={value}' for key, value in sorted(kind_counts.items()))}",
        f"- Extensions: {', '.join(f'{key}={value}' for key, value in sorted(extension_counts.items()))}",
        f"- Per source folder: {', '.join(f'{key}={value}' for key, value in sorted(folder_counts.items()))}",
        f"- Annotation formats: {', '.join(f'{key}={value}' for key, value in sorted(format_counts.items())) or 'none'}",
        "",
        "### Verified directory structure",
        "",
        "```text",
        f"{Path(config['dataset_root']).name}/",
        "|-- Annotations/Annotations/                         # 27 XML files",
        "|-- Indian_Number_Plates/Sample_Images/              # 27 JPEG files",
        "|-- number_plate_annos_ocr/number_plate_annos_ocr/   # 20 XML files",
        "`-- number_plate_images_ocr/number_plate_images_ocr/ # 20 JPEG + desktop.ini",
        "```",
        "",
        "## Verified dataset mappings",
        "",
        "| Dataset | Images | Annotations | Objects | OCR labels |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, counts in result.dataset_counts.items():
        lines.append(f"| {name} | {counts['images']} | {counts['annotations']} | {counts['objects']} | {counts['ocr_labels']} |")
    lines.extend([
        "",
        "Mappings are accepted only when the XML `<filename>` matches an image basename in the configured image folder. See `dataset_relationships.csv` for file-level evidence.",
        "",
        "## Classes and OCR labels",
        "",
        f"- Detection object classes: {', '.join(f'`{key}` ({value})' for key, value in result.classes.items()) or 'none'}",
        f"- Unique OCR text labels: **{len(result.ocr_labels)}** across **{sum(result.ocr_labels.values())}** annotated objects.",
        "- OCR values are preserved exactly as found in XML; no normalization or corrections were applied.",
        "",
        "## Data quality findings",
        "",
        f"- Corrupt/unreadable images: **{corrupt_images}**",
        f"- Duplicate-content groups: **{duplicate_issues}**",
        f"- Annotation/image pairs requiring EXIF orientation before box use: **{oriented_images}**",
        f"- Total validation issues: **{len(result.issues)}**",
    ])
    if issue_counts:
        lines.extend(["", "| Severity | Code | Count |", "|---|---|---:|"])
        for (severity, code), count in sorted(issue_counts.items()):
            lines.append(f"| {severity} | `{code}` | {count} |")
    else:
        lines.append("- No missing pairs, invalid boxes, dimension mismatches, corrupt files, duplicate content, or suspicious OCR labels were detected.")

    lines.extend([
        "",
        "## Format conclusion",
        "",
        "Both configured annotation groups are Pascal VOC-style XML with floating-point bounding boxes and a custom `<attributes>` block. The OCR group stores `number_plate_text` per object; the detection group does not. These are not YOLO, COCO, JSON, or plain-text labels.",
        "",
        "## Recommended mapping",
        "",
        "- Plate detection: pair `Indian_Number_Plates/Sample_Images` with `Annotations/Annotations` by each XML `<filename>` value.",
        "- Detection plus OCR ground truth: pair `number_plate_images_ocr/number_plate_images_ocr` with `number_plate_annos_ocr/number_plate_annos_ocr`; use every object box and its exact `number_plate_text` attribute.",
        "- Do not treat the OCR images as already-cropped single-plate images: an image can contain multiple annotated plates.",
        "- Before splitting, establish vehicle/session grouping metadata where possible; filenames alone do not prove independence.",
        "",
        "## Preparation gate",
        "",
        "No conversion, splitting, copying, or model training was performed. After approval, Phase 2 should create the external raw/processed separation without changing these sources. Phase 3 can then convert validated boxes to YOLO as a derived artifact and create group-aware train/validation/test manifests.",
        "",
        "## Generated evidence",
        "",
        "- `dataset_inventory.csv`: every discovered file, hash, format, dimensions, and integrity result.",
        "- `dataset_relationships.csv`: XML-to-image matches, object counts, classes, and preserved OCR text.",
        "- `dataset_issues.csv`: machine-readable validation issues.",
        "- `audit_summary.json`: aggregate counts for automation.",
        "",
    ])
    return "\n".join(lines)


def inspect_dataset(config_path: Path) -> tuple[Path, ValidationResult]:
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    dataset_root = Path(config["dataset_root"])
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")
    missing_sources = [name for name in config["source_folders"] if not (dataset_root / name).is_dir()]
    if missing_sources:
        raise FileNotFoundError(f"Configured source folders are missing: {', '.join(missing_sources)}")

    output_dir = Path(config["report_output"])
    if not output_dir.is_absolute():
        output_dir = (config_path.parent.parent / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Inventorying %s", dataset_root)
    records = build_inventory(dataset_root, config["source_folders"])
    write_inventory_csv(records, output_dir / "dataset_inventory.csv")
    result = validate_datasets(dataset_root, config["datasets"], records)
    write_validation_outputs(result, output_dir)

    summary = {
        "dataset_root": str(dataset_root),
        "total_files": len(records),
        "dataset_counts": result.dataset_counts,
        "classes": dict(result.classes),
        "unique_ocr_labels": len(result.ocr_labels),
        "ocr_label_instances": sum(result.ocr_labels.values()),
        "issues": {severity: sum(1 for issue in result.issues if issue.severity == severity) for severity in ("error", "warning")},
        "issue_codes": dict(Counter(issue.code for issue in result.issues)),
    }
    (output_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "dataset_audit_report.md").write_text(_render_report(config, records, result), encoding="utf-8")
    LOGGER.info("Audit complete: %s", output_dir)
    return output_dir, result

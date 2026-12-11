"""Recursive, non-mutating dataset file inventory."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps, UnidentifiedImageError

from .annotation_parser import detect_annotation_format


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ANNOTATION_EXTENSIONS = {".xml", ".json", ".txt", ".csv"}


@dataclass(frozen=True)
class InventoryRecord:
    source_folder: str
    relative_path: str
    absolute_path: str
    extension: str
    file_kind: str
    size_bytes: int
    sha256: str
    image_width: int | None = None
    image_height: int | None = None
    display_width: int | None = None
    display_height: int | None = None
    exif_orientation: int | None = None
    image_mode: str = ""
    integrity_status: str = "not_applicable"
    annotation_format: str = ""
    error: str = ""


def _hash_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_image(path: Path) -> tuple[int | None, int | None, int | None, int | None, int | None, str, str, str]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            mode = image.mode
            orientation = image.getexif().get(274)
            display_width, display_height = ImageOps.exif_transpose(image).size
        return width, height, display_width, display_height, orientation, mode, "valid", ""
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, None, None, None, None, "", "corrupt", str(exc)


def classify_file(path: Path) -> str:
    extension = path.suffix.lower()
    if extension in IMAGE_EXTENSIONS:
        return "image"
    if extension in ANNOTATION_EXTENSIONS:
        return "annotation"
    if extension in {".zip", ".7z", ".rar", ".tar", ".gz"}:
        return "archive"
    return "other"


def build_inventory(dataset_root: Path, source_folders: Iterable[str]) -> list[InventoryRecord]:
    """Inventory every file beneath configured source folders without modifying it."""
    dataset_root = Path(dataset_root)
    records: list[InventoryRecord] = []
    for source_name in source_folders:
        source_path = dataset_root / source_name
        if not source_path.is_dir():
            continue
        for path in sorted((item for item in source_path.rglob("*") if item.is_file()), key=str):
            kind = classify_file(path)
            width = height = None
            display_width = display_height = orientation = None
            mode = ""
            status = "not_applicable"
            error = ""
            annotation_format = ""
            if kind == "image":
                width, height, display_width, display_height, orientation, mode, status, error = _inspect_image(path)
            elif kind == "annotation":
                annotation_format = detect_annotation_format(path)
                status = "valid" if annotation_format == "pascal_voc_xml" else annotation_format
            try:
                content_hash = _hash_file(path)
            except OSError as exc:
                content_hash = ""
                error = str(exc)
                status = "unreadable"
            records.append(
                InventoryRecord(
                    source_folder=source_name,
                    relative_path=path.relative_to(dataset_root).as_posix(),
                    absolute_path=str(path),
                    extension=path.suffix.lower(),
                    file_kind=kind,
                    size_bytes=path.stat().st_size,
                    sha256=content_hash,
                    image_width=width,
                    image_height=height,
                    display_width=display_width,
                    display_height=display_height,
                    exif_orientation=orientation,
                    image_mode=mode,
                    integrity_status=status,
                    annotation_format=annotation_format,
                    error=error,
                )
            )
    return records


def write_inventory_csv(records: Iterable[InventoryRecord], output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(record) for record in records]
    fieldnames = list(InventoryRecord.__dataclass_fields__)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

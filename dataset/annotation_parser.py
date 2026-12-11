"""Parsers for source annotations.

The downloaded datasets currently use a Pascal VOC-like XML schema. Coordinates
are floats rather than the integer coordinates used by many VOC exporters, and
object-level attributes can contain OCR text. This module preserves those values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Mapping
import xml.etree.ElementTree as ET


class AnnotationParseError(ValueError):
    """Raised when an annotation cannot be parsed without guessing."""


@dataclass(frozen=True)
class BoundingBox:
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def is_finite(self) -> bool:
        return all(isfinite(value) for value in (self.xmin, self.ymin, self.xmax, self.ymax))


@dataclass(frozen=True)
class AnnotationObject:
    name: str
    bbox: BoundingBox
    attributes: Mapping[str, str] = field(default_factory=dict)
    difficult: bool = False
    truncated: bool = False
    occluded: bool = False


@dataclass(frozen=True)
class PascalVocAnnotation:
    path: Path
    filename: str
    width: int
    height: int
    depth: int | None
    objects: tuple[AnnotationObject, ...]
    folder: str = ""


def _required_text(parent: ET.Element, tag: str, context: Path) -> str:
    element = parent.find(tag)
    if element is None or element.text is None or not element.text.strip():
        raise AnnotationParseError(f"{context}: missing required <{tag}> value")
    return element.text.strip()


def _optional_bool(parent: ET.Element, tag: str) -> bool:
    text = parent.findtext(tag, default="0").strip().lower()
    return text in {"1", "true", "yes"}


def _parse_positive_int(parent: ET.Element, tag: str, context: Path) -> int:
    text = _required_text(parent, tag, context)
    try:
        value = int(float(text))
    except ValueError as exc:
        raise AnnotationParseError(f"{context}: invalid <{tag}> value {text!r}") from exc
    if value <= 0:
        raise AnnotationParseError(f"{context}: <{tag}> must be positive, got {value}")
    return value


def _parse_float(parent: ET.Element, tag: str, context: Path) -> float:
    text = _required_text(parent, tag, context)
    try:
        return float(text)
    except ValueError as exc:
        raise AnnotationParseError(f"{context}: invalid <{tag}> value {text!r}") from exc


def detect_annotation_format(path: Path) -> str:
    """Identify a supported annotation format from content, not extension alone."""
    if path.suffix.lower() != ".xml":
        return "unknown"
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return "invalid_xml"
    if root.tag == "annotation" and root.find("filename") is not None and root.find("size") is not None:
        return "pascal_voc_xml"
    return "xml_unknown_schema"


def parse_pascal_voc(path: Path) -> PascalVocAnnotation:
    """Parse a Pascal VOC-like XML file while preserving custom attributes."""
    path = Path(path)
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise AnnotationParseError(f"{path}: cannot parse XML: {exc}") from exc
    if root.tag != "annotation":
        raise AnnotationParseError(f"{path}: expected <annotation> root, found <{root.tag}>")

    filename = _required_text(root, "filename", path)
    size = root.find("size")
    if size is None:
        raise AnnotationParseError(f"{path}: missing required <size>")
    width = _parse_positive_int(size, "width", path)
    height = _parse_positive_int(size, "height", path)
    depth_text = size.findtext("depth", default="").strip()
    try:
        depth = int(depth_text) if depth_text else None
    except ValueError as exc:
        raise AnnotationParseError(f"{path}: invalid <depth> value {depth_text!r}") from exc

    objects: list[AnnotationObject] = []
    for index, element in enumerate(root.findall("object"), start=1):
        object_context = Path(f"{path} [object {index}]")
        name = _required_text(element, "name", object_context)
        box = element.find("bndbox")
        if box is None:
            raise AnnotationParseError(f"{object_context}: missing <bndbox>")
        bbox = BoundingBox(
            xmin=_parse_float(box, "xmin", object_context),
            ymin=_parse_float(box, "ymin", object_context),
            xmax=_parse_float(box, "xmax", object_context),
            ymax=_parse_float(box, "ymax", object_context),
        )
        attributes: dict[str, str] = {}
        for attribute in element.findall("./attributes/attribute"):
            key = attribute.findtext("name", default="").strip()
            if key:
                attributes[key] = attribute.findtext("value", default="").strip()
        objects.append(
            AnnotationObject(
                name=name,
                bbox=bbox,
                attributes=attributes,
                difficult=_optional_bool(element, "difficult"),
                truncated=_optional_bool(element, "truncated"),
                occluded=_optional_bool(element, "occluded"),
            )
        )

    return PascalVocAnnotation(
        path=path,
        filename=filename,
        width=width,
        height=height,
        depth=depth,
        objects=tuple(objects),
        folder=root.findtext("folder", default="").strip(),
    )

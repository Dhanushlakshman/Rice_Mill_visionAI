"""Safe number-plate cropping from detector bounding boxes."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor
from typing import Any, Sequence


@dataclass(frozen=True)
class CropResult:
    """A cropped plate and the clamped pixel bounds used to create it."""

    image: Any
    bounds: tuple[int, int, int, int]


def crop_plate(
    image: Any,
    bbox: Sequence[float],
    padding_ratio: float = 0.08,
    minimum_size: int = 4,
) -> CropResult:
    """Crop a plate, adding proportional padding and clamping to the image.

    The input is any NumPy-like ``H x W`` or ``H x W x C`` array. Detector
    coordinates may be floats and may extend slightly beyond the image.
    """

    if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
        raise ValueError("image must be a non-empty NumPy-like image array")
    if len(bbox) != 4:
        raise ValueError("bbox must contain xmin, ymin, xmax, ymax")
    if padding_ratio < 0:
        raise ValueError("padding_ratio must be non-negative")

    height, width = int(image.shape[0]), int(image.shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("image has invalid dimensions")

    xmin, ymin, xmax, ymax = (float(value) for value in bbox)
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"invalid bounding box: {tuple(bbox)!r}")

    pad_x = (xmax - xmin) * padding_ratio
    pad_y = (ymax - ymin) * padding_ratio
    left = max(0, floor(xmin - pad_x))
    top = max(0, floor(ymin - pad_y))
    right = min(width, ceil(xmax + pad_x))
    bottom = min(height, ceil(ymax + pad_y))

    if right - left < minimum_size or bottom - top < minimum_size:
        raise ValueError("clamped plate crop is too small")

    return CropResult(image=image[top:bottom, left:right].copy(), bounds=(left, top, right, bottom))

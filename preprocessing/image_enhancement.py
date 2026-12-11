"""Conservative plate-image enhancement for OCR."""

from __future__ import annotations

from typing import Any


def enhance_plate(
    image: Any,
    target_height: int = 96,
    clahe_clip_limit: float = 2.0,
    denoise: bool = True,
) -> dict[str, Any]:
    """Return complementary OCR inputs without modifying the source image.

    ``color`` is useful for modern recognizers, ``gray`` improves contrast, and
    ``binary`` can help older or low-quality plates. OCR can score all variants
    and retain the most confident valid result.
    """

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError("OpenCV is required for plate enhancement") from exc

    if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
        raise ValueError("image must be a non-empty NumPy-like image array")
    if target_height <= 0:
        raise ValueError("target_height must be positive")

    source = image.copy()
    height, width = source.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("image has invalid dimensions")

    if height < target_height:
        scale = target_height / height
        source = cv2.resize(
            source,
            (max(1, round(width * scale)), target_height),
            interpolation=cv2.INTER_CUBIC,
        )

    if len(source.shape) == 2:
        gray = source
        color = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
    else:
        color = source
        gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)

    if denoise:
        gray = cv2.bilateralFilter(gray, 7, 35, 35)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        9,
    )
    return {"color": color, "gray": gray, "binary": binary}

"""PaddleOCR text-recognition adapter with testable result parsing."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any, Iterable

from .plate_validator import normalize_plate_text, validate_indian_plate

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class OCRResult:
    text: str
    normalized_text: str
    confidence: float
    variant: str = "source"


def _walk_recognition_values(value: Any) -> Iterable[tuple[str, float]]:
    """Extract rec_text/rec_score pairs from PaddleOCR/PaddleX result shapes."""

    if hasattr(value, "json"):
        json_value = value.json
        value = json_value() if callable(json_value) else json_value
    if isinstance(value, dict):
        text = value.get("rec_text") or value.get("text")
        score = value.get("rec_score", value.get("score"))
        if isinstance(text, str) and score is not None:
            try:
                yield text, float(score)
            except (TypeError, ValueError):
                pass
        for nested in value.values():
            yield from _walk_recognition_values(nested)
    elif isinstance(value, (list, tuple)):
        if (
            len(value) == 2
            and isinstance(value[0], str)
            and isinstance(value[1], (int, float))
        ):
            yield value[0], float(value[1])
        else:
            for nested in value:
                yield from _walk_recognition_values(nested)


class PaddleOCREngine:
    """Recognize already-cropped plates with PaddleOCR's recognition model."""

    def __init__(
        self,
        model_name: str = "PP-OCRv5_mobile_rec",
        device: str = "cpu",
        minimum_confidence: float = 0.25,
        cache_dir: str | Path | None = None,
        backend: Any | None = None,
    ) -> None:
        self.minimum_confidence = minimum_confidence
        if backend is not None:
            self.backend = backend
            return
        if cache_dir is not None:
            os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(Path(cache_dir).resolve()))
        try:
            from paddleocr import TextRecognition
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise RuntimeError(
                "PaddleOCR is not installed. Install requirements-inference.txt "
                "in the configured runtime environment."
            ) from exc
        self.backend = TextRecognition(model_name=model_name, device=device)

    def recognize(self, image: Any, variant: str = "source") -> OCRResult | None:
        prepared_image = image
        if hasattr(image, "shape") and len(image.shape) == 2:
            try:
                import numpy as np
            except ImportError as exc:  # pragma: no cover - runtime dependency
                raise RuntimeError("NumPy is required to prepare grayscale OCR images") from exc
            prepared_image = np.repeat(image[:, :, None], 3, axis=2)
        elif hasattr(image, "shape") and len(image.shape) == 3 and image.shape[2] == 1:
            try:
                import numpy as np
            except ImportError as exc:  # pragma: no cover - runtime dependency
                raise RuntimeError("NumPy is required to prepare grayscale OCR images") from exc
            prepared_image = np.repeat(image, 3, axis=2)
        predictions = self.backend.predict(input=prepared_image, batch_size=1)
        candidates = [
            OCRResult(text, normalize_plate_text(text), score, variant)
            for result in predictions
            for text, score in _walk_recognition_values(result)
            if score >= self.minimum_confidence and normalize_plate_text(text)
        ]
        if not candidates:
            LOGGER.debug("No OCR result exceeded confidence %.3f", self.minimum_confidence)
            return None
        return max(candidates, key=lambda candidate: candidate.confidence)

    def recognize_variants(
        self,
        variants: dict[str, Any],
        prefer_valid_indian_format: bool = True,
    ) -> OCRResult | None:
        results = [self.recognize(image, name) for name, image in variants.items()]
        candidates = [result for result in results if result is not None]
        if prefer_valid_indian_format:
            valid_candidates = [
                result for result in candidates if validate_indian_plate(result.text).is_valid
            ]
            if valid_candidates:
                candidates = valid_candidates
        return max(candidates, key=lambda candidate: candidate.confidence, default=None)

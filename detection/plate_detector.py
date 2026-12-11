"""Ultralytics-based number-plate detector wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PlateDetection:
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str


class PlateDetector:
    """Load, train, validate, and run a small YOLO plate detector."""

    def __init__(self, model_path: str | Path, backend: Any | None = None) -> None:
        self.model_path = str(model_path)
        if backend is not None:
            self.model = backend
        else:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Ultralytics is not installed in this Python environment. "
                    "Run inference with the configured ai_gpu environment."
                ) from exc
            self.model = YOLO(self.model_path)

    def train(self, **kwargs: Any) -> Any:
        return self.model.train(**kwargs)

    def validate(self, **kwargs: Any) -> Any:
        return self.model.val(**kwargs)

    def predict(self, source: Any, **kwargs: Any) -> Any:
        normalized_source = str(source) if isinstance(source, Path) else source
        return self.model.predict(source=normalized_source, **kwargs)

    def detect(self, source: Any, **kwargs: Any) -> list[PlateDetection]:
        """Return a stable, framework-neutral representation of detections."""

        results = self.predict(source, **kwargs)
        detections: list[PlateDetection] = []
        for result in results:
            names = result.names
            boxes = result.boxes
            if boxes is None:
                continue
            coordinates = boxes.xyxy.detach().cpu().tolist()
            confidences = boxes.conf.detach().cpu().tolist()
            class_ids = boxes.cls.detach().cpu().tolist()
            for bbox, confidence, class_id_value in zip(coordinates, confidences, class_ids):
                class_id = int(class_id_value)
                class_name = names[class_id] if isinstance(names, dict) else names[class_id]
                detections.append(
                    PlateDetection(
                        bbox=tuple(float(value) for value in bbox),
                        confidence=float(confidence),
                        class_id=class_id,
                        class_name=str(class_name),
                    )
                )
        return detections

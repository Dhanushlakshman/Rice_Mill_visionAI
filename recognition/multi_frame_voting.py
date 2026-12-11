"""Confidence-weighted consensus across video frames and vehicle tracks."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .plate_validator import validate_indian_plate


@dataclass(frozen=True)
class VoteResult:
    track_id: str
    plate_text: str
    observation_count: int
    weighted_score: float
    mean_confidence: float
    accepted: bool


class MultiFrameVoter:
    """Accumulate exact normalized readings independently for each track."""

    def __init__(self, minimum_observations: int = 3, require_valid_plate: bool = True) -> None:
        if minimum_observations <= 0:
            raise ValueError("minimum_observations must be positive")
        self.minimum_observations = minimum_observations
        self.require_valid_plate = require_valid_plate
        self._observations: dict[str, list[tuple[str, float]]] = defaultdict(list)

    def add(self, track_id: str | int, text: str, confidence: float) -> bool:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        validation = validate_indian_plate(text)
        if self.require_valid_plate and not validation.is_valid:
            return False
        if not validation.normalized_text:
            return False
        self._observations[str(track_id)].append((validation.normalized_text, confidence))
        return True

    def result(self, track_id: str | int) -> VoteResult | None:
        key = str(track_id)
        observations = self._observations.get(key, [])
        if not observations:
            return None
        grouped: dict[str, list[float]] = defaultdict(list)
        for text, confidence in observations:
            grouped[text].append(confidence)
        plate_text, confidences = max(
            grouped.items(),
            key=lambda item: (sum(item[1]), len(item[1]), max(item[1]), item[0]),
        )
        count = len(confidences)
        return VoteResult(
            track_id=key,
            plate_text=plate_text,
            observation_count=count,
            weighted_score=sum(confidences),
            mean_confidence=sum(confidences) / count,
            accepted=count >= self.minimum_observations,
        )

    def clear(self, track_id: str | int) -> None:
        self._observations.pop(str(track_id), None)

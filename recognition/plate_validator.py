"""Normalization and validation for common Indian registration formats."""

from __future__ import annotations

from dataclasses import dataclass
import re


STATE_CODES = frozenset(
    {
        "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
        "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
        "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
        "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "UA", "WB",
    }
)

_STANDARD = re.compile(
    r"^(?P<state>[A-Z]{2})(?P<district>\d{1,2})(?P<series>[A-Z]{1,3})(?P<number>\d{1,4})$"
)
_BHARAT = re.compile(r"^(?P<year>\d{2})BH(?P<number>\d{4})(?P<series>[A-Z]{1,2})$")
_DIPLOMATIC = re.compile(r"^(?P<prefix>\d{1,3})(?P<mission>CD|CC|UN)(?P<number>\d{1,4})$")


@dataclass(frozen=True)
class PlateValidationResult:
    raw_text: str
    normalized_text: str
    is_valid: bool
    format_name: str | None = None
    state_code: str | None = None
    reason: str | None = None


def normalize_plate_text(text: str) -> str:
    """Uppercase text and remove separators without guessing characters."""

    return re.sub(r"[^A-Z0-9]", "", text.upper())


def validate_indian_plate(text: str) -> PlateValidationResult:
    """Validate standard state, Bharat-series, and diplomatic registrations."""

    normalized = normalize_plate_text(text)
    if not normalized:
        return PlateValidationResult(text, normalized, False, reason="empty plate text")

    match = _STANDARD.fullmatch(normalized)
    if match:
        state = match.group("state")
        if state not in STATE_CODES:
            return PlateValidationResult(
                text, normalized, False, state_code=state, reason="unknown state or union-territory code"
            )
        return PlateValidationResult(text, normalized, True, "standard", state)

    if _BHARAT.fullmatch(normalized):
        return PlateValidationResult(text, normalized, True, "bharat_series")
    if _DIPLOMATIC.fullmatch(normalized):
        return PlateValidationResult(text, normalized, True, "diplomatic")

    return PlateValidationResult(text, normalized, False, reason="unsupported Indian registration format")

"""OCR, plate validation, and temporal consensus for ANPR."""

from .multi_frame_voting import MultiFrameVoter, VoteResult
from .ocr_engine import OCRResult, PaddleOCREngine
from .plate_validator import PlateValidationResult, validate_indian_plate

__all__ = [
    "MultiFrameVoter",
    "OCRResult",
    "PaddleOCREngine",
    "PlateValidationResult",
    "VoteResult",
    "validate_indian_plate",
]

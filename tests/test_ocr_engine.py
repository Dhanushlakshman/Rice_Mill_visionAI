import unittest

import numpy as np

from recognition.ocr_engine import PaddleOCREngine


class FakeBackend:
    def predict(self, input, batch_size):  # noqa: A002 - mirrors PaddleOCR API
        if hasattr(input, "shape"):
            assert input.shape[2] == 3
        return [{"res": {"rec_text": " TN 38 AB 1234 ", "rec_score": 0.91}}]


class OCREngineTests(unittest.TestCase):
    def test_parses_backend_result_without_loading_model(self) -> None:
        engine = PaddleOCREngine(backend=FakeBackend(), minimum_confidence=0.5)
        result = engine.recognize(object())
        self.assertIsNotNone(result)
        self.assertEqual(result.normalized_text, "TN38AB1234")
        self.assertAlmostEqual(result.confidence, 0.91)

    def test_expands_grayscale_input_to_three_channels(self) -> None:
        engine = PaddleOCREngine(backend=FakeBackend())
        result = engine.recognize(np.zeros((20, 80), dtype=np.uint8), "gray")
        self.assertEqual(result.variant, "gray")

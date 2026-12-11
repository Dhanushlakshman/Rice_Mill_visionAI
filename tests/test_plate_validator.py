import unittest

from recognition.plate_validator import normalize_plate_text, validate_indian_plate


class PlateValidatorTests(unittest.TestCase):
    def test_accepts_tamil_nadu_plate_with_separators(self) -> None:
        result = validate_indian_plate("tn 38-ab-1234")
        self.assertTrue(result.is_valid)
        self.assertEqual(result.normalized_text, "TN38AB1234")
        self.assertEqual(result.state_code, "TN")

    def test_accepts_other_indian_and_bharat_formats(self) -> None:
        self.assertTrue(validate_indian_plate("KA01M1234").is_valid)
        self.assertTrue(validate_indian_plate("22BH1234AA").is_valid)

    def test_rejects_unknown_state_without_guessing(self) -> None:
        result = validate_indian_plate("ZZ01AB1234")
        self.assertFalse(result.is_valid)
        self.assertEqual(normalize_plate_text(" zz-01 ab 1234 "), "ZZ01AB1234")

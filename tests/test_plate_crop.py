import unittest

import numpy as np

from preprocessing.plate_crop import crop_plate


class PlateCropTests(unittest.TestCase):
    def test_clamps_padded_crop_to_image(self) -> None:
        image = np.zeros((50, 100, 3), dtype=np.uint8)
        result = crop_plate(image, (-5, 10, 40, 30), padding_ratio=0.1)
        self.assertEqual(result.bounds[0], 0)
        self.assertEqual(result.image.shape[:2], (
            result.bounds[3] - result.bounds[1],
            result.bounds[2] - result.bounds[0],
        ))

    def test_rejects_inverted_box(self) -> None:
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            crop_plate(image, (10, 10, 5, 15))

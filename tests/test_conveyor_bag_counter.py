import unittest

from analytics.conveyor_bag_counter import BagCounterConfig


class ConveyorBagCounterConfigTests(unittest.TestCase):
    def test_requires_sustained_clearance_configuration(self) -> None:
        config = BagCounterConfig(
            minimum_clear_frames=5,
            counting_direction_label="TOWARD VEHICLE",
        )
        self.assertEqual(config.minimum_clear_frames, 5)
        self.assertEqual(config.counting_direction_label, "TOWARD VEHICLE")

    def test_rejects_non_positive_clearance_frames(self) -> None:
        with self.assertRaisesRegex(ValueError, "minimum_clear_frames"):
            BagCounterConfig(minimum_clear_frames=0)


if __name__ == "__main__":
    unittest.main()

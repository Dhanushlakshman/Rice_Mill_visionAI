import unittest

from dataset.dataset_splitter import SplitRatios, assert_no_group_leakage, assign_grouped_splits


class DatasetSplitterTests(unittest.TestCase):
    def test_assignments_are_deterministic_and_cover_all_splits(self) -> None:
        groups = {f"image-{index}": 1 for index in range(20)}
        first = assign_grouped_splits(groups, SplitRatios(), seed=42)
        second = assign_grouped_splits(groups, SplitRatios(), seed=42)
        self.assertEqual(first, second)
        self.assertEqual(set(first.values()), {"train", "val", "test"})

    def test_detects_group_leakage(self) -> None:
        rows = [
            {"group_id": "same-image", "split": "train"},
            {"group_id": "same-image", "split": "test"},
        ]
        with self.assertRaises(ValueError):
            assert_no_group_leakage(rows)


if __name__ == "__main__":
    unittest.main()

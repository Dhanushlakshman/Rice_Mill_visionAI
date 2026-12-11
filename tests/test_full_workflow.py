import unittest

from analytics.full_workflow import WorkflowStageRange, validate_stage_ranges


class FullWorkflowTests(unittest.TestCase):
    def _ranges(self) -> list[WorkflowStageRange]:
        return [
            WorkflowStageRange("entry", 0.0, 8.75),
            WorkflowStageRange("unloading", 8.75, 20.25),
            WorkflowStageRange("counter", 20.25, 33.72),
            WorkflowStageRange("loading", 33.72, 53.95),
            WorkflowStageRange("exit", 53.95, 63.23),
        ]

    def test_accepts_ordered_non_overlapping_demo_stages(self) -> None:
        self.assertEqual(validate_stage_ranges(self._ranges(), 63.24), self._ranges())

    def test_rejects_overlapping_stage_ranges(self) -> None:
        ranges = self._ranges()
        ranges[2] = WorkflowStageRange("counter", 19.0, 33.72)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            validate_stage_ranges(ranges, 63.24)

    def test_rejects_wrong_stage_order(self) -> None:
        ranges = self._ranges()
        ranges[0], ranges[1] = ranges[1], ranges[0]
        with self.assertRaisesRegex(ValueError, "ordered"):
            validate_stage_ranges(ranges, 63.24)


if __name__ == "__main__":
    unittest.main()

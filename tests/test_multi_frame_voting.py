import unittest

from recognition.multi_frame_voting import MultiFrameVoter


class MultiFrameVotingTests(unittest.TestCase):
    def test_selects_confidence_weighted_consensus(self) -> None:
        voter = MultiFrameVoter(minimum_observations=2)
        voter.add(7, "TN38AB1234", 0.80)
        voter.add(7, "TN38AB1234", 0.90)
        voter.add(7, "TN38AB1235", 0.95)
        result = voter.result(7)
        self.assertEqual(result.plate_text, "TN38AB1234")
        self.assertTrue(result.accepted)

    def test_rejects_invalid_format(self) -> None:
        voter = MultiFrameVoter()
        self.assertFalse(voter.add("car-1", "NOT A PLATE", 0.99))
        self.assertIsNone(voter.result("car-1"))

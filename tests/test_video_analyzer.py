import unittest

from analytics.video_analyzer import (
    VideoAnalysisConfig,
    _SimplePlateTracker,
    _fuzzy_support_count,
    _is_plausible_plate,
    _merge_cross_track_consensus,
)
from detection.plate_detector import PlateDetection


class VideoAnalyzerTests(unittest.TestCase):
    def test_filters_large_vehicle_box_and_keeps_plate_box(self) -> None:
        config = VideoAnalysisConfig()
        vehicle = PlateDetection((0, 600, 700, 1200), 0.5, 0, "number_plate")
        plate = PlateDetection((290, 660, 430, 720), 0.2, 0, "number_plate")
        self.assertFalse(_is_plausible_plate(vehicle, 720, 1280, config))
        self.assertTrue(_is_plausible_plate(plate, 720, 1280, config))

    def test_tracker_keeps_id_for_overlapping_detections(self) -> None:
        tracker = _SimplePlateTracker(iou_threshold=0.15, max_age_frames=30)
        first = PlateDetection((100, 100, 200, 140), 0.5, 0, "number_plate")
        second = PlateDetection((105, 102, 205, 142), 0.6, 0, "number_plate")
        first_track = tracker.update([first], 1)[0][0]
        second_track = tracker.update([second], 4)[0][0]
        self.assertEqual(first_track.track_id, second_track.track_id)

    def test_fuzzy_support_counts_nearby_frame_reads(self) -> None:
        observations = [
            {"normalized_text": "UP1AEH101"},
            {"normalized_text": "P14EH101"},
            {"normalized_text": "P1E101"},
            {"normalized_text": "UNRELATED"},
        ]
        self.assertEqual(_fuzzy_support_count("UP1AEH101", observations), 3)

    def test_rear_lane_roi_rejects_plate_from_opposite_side(self) -> None:
        config = VideoAnalysisConfig(
            roi_left_ratio=0.15, roi_right_ratio=0.85,
            roi_top_ratio=0.68, roi_bottom_ratio=0.98,
        )
        rear_lane = PlateDetection((280, 980, 440, 1040), 0.8, 0, "number_plate")
        opposite_side = PlateDetection((580, 650, 700, 700), 0.8, 0, "number_plate")
        self.assertTrue(_is_plausible_plate(rear_lane, 720, 1280, config))
        self.assertFalse(_is_plausible_plate(opposite_side, 720, 1280, config))

    def test_merges_fragmented_valid_rear_plate_tracks(self) -> None:
        vehicles = [
            {
                "track_id": 1, "final_plate": "GA03V1095", "accepted": False,
                "vote_count": 1, "mean_ocr_confidence": 0.72,
                "first_seen_seconds": 0.13, "last_seen_seconds": 0.13,
                "decision_method": "valid_anchor_fuzzy_support",
            },
            {
                "track_id": 2, "final_plate": "GA03AV1095", "accepted": False,
                "vote_count": 1, "mean_ocr_confidence": 0.86,
                "first_seen_seconds": 0.73, "last_seen_seconds": 0.73,
                "decision_method": "valid_anchor_fuzzy_support",
            },
        ]
        config = VideoAnalysisConfig(cross_track_merge=True, minimum_votes=2)
        _merge_cross_track_consensus(vehicles, config)
        self.assertTrue(vehicles[1]["accepted"])
        self.assertEqual(vehicles[1]["vote_count"], 2)
        self.assertEqual(vehicles[1]["merged_track_ids"], [1, 2])


if __name__ == "__main__":
    unittest.main()

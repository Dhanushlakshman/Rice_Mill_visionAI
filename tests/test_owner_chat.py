import unittest

from app import _owner_chat_intent, _owner_chat_suggestions, _with_demo_gate_times


class OwnerChatIntentTests(unittest.TestCase):
    def test_greeting_does_not_match_hi_inside_vehicle(self) -> None:
        self.assertEqual(_owner_chat_intent("Hi"), "greeting")
        self.assertEqual(_owner_chat_intent("hlo"), "greeting")
        self.assertEqual(_owner_chat_intent("good morning"), "greeting")
        self.assertEqual(_owner_chat_intent("What is the exit vehicle number?"), "exit")

    def test_derives_demo_gate_times_for_older_saved_run(self) -> None:
        summary = {
            "created_at_utc": "2026-12-10T10:00:10+00:00",
            "elapsed_seconds": 10,
            "stages": {
                "entry": {"start_seconds": 0},
                "exit": {"start_seconds": 50},
            },
        }
        enriched = _with_demo_gate_times(summary)
        self.assertEqual(enriched["demo_gate_in_time_utc"], "2026-12-10T10:00:00+00:00")
        self.assertEqual(enriched["demo_gate_out_time_utc"], "2026-12-10T10:00:50+00:00")
        self.assertEqual(enriched["time_basis"], "DEMO_ANALYSIS_CLOCK_PLUS_VIDEO_OFFSET")

    def test_routes_entry_and_common_vehicle_misspelling(self) -> None:
        self.assertEqual(_owner_chat_intent("What is the entry plate?"), "entry")
        self.assertEqual(_owner_chat_intent("latest vechicle number"), "entry")
        self.assertEqual(_owner_chat_intent("How many gate entries count?"), "entry")

    def test_routes_combined_plate_question(self) -> None:
        self.assertEqual(
            _owner_chat_intent("What are the entry and exit plates?"),
            "entry_exit",
        )

    def test_distinguishes_loading_and_unloading_time(self) -> None:
        self.assertEqual(_owner_chat_intent("How long did unloading take?"), "unloading")
        self.assertEqual(_owner_chat_intent("How long did loading take?"), "loading")

    def test_routes_count_questions(self) -> None:
        self.assertEqual(_owner_chat_intent("How many paddy bags were counted?"), "bags")
        self.assertEqual(_owner_chat_intent("bag cont enna?"), "bags")
        self.assertEqual(_owner_chat_intent("How many packages were loaded?"), "loading")

    def test_explains_different_counting_methods(self) -> None:
        self.assertEqual(
            _owner_chat_intent("Why are unloading bags 3 and counter bags 6?"),
            "count_difference",
        )

    def test_routes_operational_questions(self) -> None:
        self.assertEqual(_owner_chat_intent("Give me the complete status"), "summary")
        self.assertEqual(_owner_chat_intent("How many sessions are there?"), "sessions")
        self.assertEqual(_owner_chat_intent("What needs review?"), "pending")
        self.assertEqual(_owner_chat_intent("What is the total weight?"), "weight")
        self.assertEqual(_owner_chat_intent("Is the model accurate?"), "confidence")

    def test_returns_unknown_for_unavailable_domain(self) -> None:
        self.assertEqual(_owner_chat_intent("What will the weather be tomorrow?"), "unknown")

    def test_each_response_has_follow_up_suggestions(self) -> None:
        for intent in ("summary", "bags", "loading", "exit", "unknown"):
            suggestions = _owner_chat_suggestions(intent)
            self.assertGreaterEqual(len(suggestions), 3)
            self.assertTrue(all(isinstance(item, str) and item for item in suggestions))


if __name__ == "__main__":
    unittest.main()

import unittest

from app.chat import answer_question
from app.events import build_events
from app.search import EvidenceSearch


def person_event(name: str, start: float, end: float) -> dict:
    return {
        "event_type": "presence",
        "subject": name,
        "subject_label": name,
        "class_name": "person",
        "start_time_seconds": start,
        "end_time_seconds": end,
        "description": f"{name} was visible from {start:.1f}s to {end:.1f}s.",
        "confidence": 0.8,
    }


class EvidenceLogicTests(unittest.TestCase):
    def setUp(self):
        self.evidence = [
            person_event("person_1", 0.0, 5.0),
            person_event("person_2", 1.0, 6.0),
            person_event("person_3", 2.0, 7.0),
            {"event_type": "semantic_observation", "subject": "scene", "description": "A store counter is visible."},
        ]

    def test_people_count_answer_includes_all_unique_ids(self):
        result = answer_question("How many people are detected?", self.evidence)

        self.assertEqual(result["provider"], "deterministic_tracker_count")
        self.assertIn("People detected: 3 unique tracked IDs", result["answer"])
        for person_id in ("person_1", "person_2", "person_3"):
            self.assertIn(person_id, result["answer"])

    def test_people_list_answer_includes_all_time_ranges(self):
        result = answer_question("List every person and their visible time range", self.evidence)

        self.assertEqual(result["provider"], "deterministic_tracker_list")
        self.assertIn("Visible time ranges: 3 tracked people", result["answer"])
        self.assertIn("| person_2 | 1.0s–6.0s |", result["answer"])

    def test_search_keeps_complete_evidence_for_people_questions(self):
        search = EvidenceSearch.__new__(EvidenceSearch)
        search.collection = None

        result = search.query("video", "how many people are detected?", self.evidence)

        self.assertEqual(result, self.evidence)

    def test_event_builder_creates_presence_and_proximity_events(self):
        observations = [
            {"track_id": "person_1", "class_id": 0, "class_name": "person", "timestamp_seconds": 0.0, "confidence": 0.9, "box": [0, 0, 100, 200]},
            {"track_id": "person_2", "class_id": 0, "class_name": "person", "timestamp_seconds": 0.0, "confidence": 0.8, "box": [20, 0, 120, 200]},
            {"track_id": "person_1", "class_id": 0, "class_name": "person", "timestamp_seconds": 2.0, "confidence": 0.9, "box": [0, 0, 100, 200]},
        ]

        events = build_events(observations)
        event_types = {event["event_type"] for event in events}

        self.assertIn("presence", event_types)
        self.assertIn("proximity", event_types)
        self.assertTrue(any("person_1 and person_2" in event["subject"] for event in events))


if __name__ == "__main__":
    unittest.main()

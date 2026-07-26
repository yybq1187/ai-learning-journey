"""Regression tests for the first-week JSONL learning exercise."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_io import DEFAULT_DATA_PATH, load_and_validate_jsonl, summarize_records  # noqa: E402


class DataIoTests(unittest.TestCase):
    def test_sample_data_is_valid_and_balanced_by_topic(self) -> None:
        result = load_and_validate_jsonl(DEFAULT_DATA_PATH)

        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.records), 20)

        summary = summarize_records(result.records)
        self.assertEqual(summary["topic_counts"], {
            "algebra": 4,
            "calculus": 4,
            "linear_algebra": 4,
            "probability": 4,
            "statistics": 4,
        })
        self.assertEqual(summary["difficulty_counts"], {"easy": 5, "hard": 5, "medium": 10})

    def test_duplicate_id_is_reported(self) -> None:
        record = {
            "id": "duplicate-001",
            "topic": "algebra",
            "subtopic": "sample",
            "difficulty": "easy",
            "question_type": "short_answer",
            "question": "A sample question.",
            "answer_format": "text",
            "verifier_type": "rule_based",
            "source_note": "self-authored learning sample",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.jsonl"
            path.write_text("\n".join([json.dumps(record), json.dumps(record)]), encoding="utf-8")
            result = load_and_validate_jsonl(path)

        self.assertEqual(len(result.records), 1)
        self.assertEqual(len(result.errors), 1)
        self.assertIn("duplicate id", result.errors[0])

    def test_invalid_difficulty_is_reported(self) -> None:
        record = {
            "id": "invalid-001",
            "topic": "algebra",
            "subtopic": "sample",
            "difficulty": "advanced",
            "question_type": "short_answer",
            "question": "A sample question.",
            "answer_format": "text",
            "verifier_type": "rule_based",
            "source_note": "self-authored learning sample",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.jsonl"
            path.write_text(json.dumps(record), encoding="utf-8")
            result = load_and_validate_jsonl(path)

        self.assertEqual(result.records, [])
        self.assertEqual(len(result.errors), 1)
        self.assertIn("difficulty must be one of", result.errors[0])


if __name__ == "__main__":
    unittest.main()

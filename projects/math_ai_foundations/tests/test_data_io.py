"""检验阶段一源数据约定和常见坏数据的回归测试。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_io import DEFAULT_DATA_PATH, load_and_validate_jsonl, summarize_records  # noqa: E402


def valid_record() -> dict[str, object]:
    return {"id": "sample-001", "topic": "algebra", "subtopic": "sample", "template_family": "sample-family",
            "difficulty": "easy", "question_type": "calculation", "question": "A sample question.",
            "answer_format": "text", "verifier_type": "exact_value", "source_note": "我为测试编写的学习样例",
            "reference_answer": "1", "answer_kind": "exact", "required_keywords": []}


class DataIoTests(unittest.TestCase):
    def test_stage_one_dataset_is_valid_and_balanced_by_topic(self) -> None:
        result = load_and_validate_jsonl(DEFAULT_DATA_PATH)
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.records), 100)
        summary = summarize_records(result.records)
        self.assertEqual(summary["topic_counts"], {topic: 20 for topic in ("algebra", "calculus", "linear_algebra", "probability", "statistics")})
        self.assertEqual(summary["answer_kind_counts"], {"exact": 80, "keyword_rubric": 20})
        self.assertEqual(len({record["question"] for record in result.records}), 100)

    def test_fraction_answers_use_exact_reduced_text(self) -> None:
        result = load_and_validate_jsonl(DEFAULT_DATA_PATH)
        answers = {record["question"]: record["reference_answer"] for record in result.records}
        self.assertEqual(answers["样本 2、3、5 的算术平均数是多少？"], "10/3")
        self.assertEqual(answers["数据 0、3 的总体方差是多少？"], "9/4")

    def test_duplicate_id_is_reported(self) -> None:
        record = valid_record()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.jsonl"
            path.write_text("\n".join([json.dumps(record), json.dumps(record)]), encoding="utf-8")
            result = load_and_validate_jsonl(path)
        self.assertEqual(len(result.records), 1)
        self.assertEqual(len(result.errors), 1)
        self.assertIn("duplicate id", result.errors[0])

    def test_missing_reference_answer_is_reported(self) -> None:
        record = valid_record(); del record["reference_answer"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.jsonl"; path.write_text(json.dumps(record), encoding="utf-8")
            result = load_and_validate_jsonl(path)
        self.assertEqual(result.records, [])
        self.assertIn("missing required field", result.errors[0])

    def test_illegal_answer_kind_and_keyword_rule_are_reported(self) -> None:
        record = valid_record(); record["answer_kind"] = "free_form"; record["required_keywords"] = ["unexpected"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.jsonl"; path.write_text(json.dumps(record), encoding="utf-8")
            result = load_and_validate_jsonl(path)
        self.assertGreaterEqual(len(result.errors), 1)
        self.assertTrue(any("answer_kind" in error for error in result.errors))

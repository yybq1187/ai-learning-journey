"""检验阶段二任务生成、数据契约和答案隔离边界。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from build_task_subset import build_subset, load_source_records  # noqa: E402
from task_data import DEFAULT_DATA_PATH, build_prompt_input, load_and_validate_tasks, summarize_tasks  # noqa: E402


class TaskDataTests(unittest.TestCase):
    def test_fixed_subset_is_valid_and_balanced(self) -> None:
        result = load_and_validate_tasks(DEFAULT_DATA_PATH)
        self.assertEqual(result.errors, [])
        summary = summarize_tasks(result.records)
        self.assertEqual(summary["task_count"], 10)
        self.assertEqual(set(summary["topic_counts"].values()), {2})
        self.assertEqual(summary["answer_kind_counts"], {"exact": 5, "keyword_rubric": 5})
        self.assertEqual(len({record["question"] for record in result.records}), 10)

    def test_prompt_input_excludes_all_evaluation_fields(self) -> None:
        record = load_and_validate_tasks(DEFAULT_DATA_PATH).records[0]
        prompt_input = build_prompt_input(record)
        self.assertEqual(set(prompt_input), {"task_id", "topic", "difficulty", "question"})
        rendered = json.dumps(prompt_input, ensure_ascii=False)
        self.assertNotIn(record["evaluation"]["reference_answer"], rendered)
        self.assertNotIn("reference_answer", rendered)

    def test_generator_keeps_selected_source_records_deterministic(self) -> None:
        source_path = PROJECT_ROOT.parent / "math_ai_foundations" / "data" / "sample" / "math_tasks_sample.jsonl"
        first = build_subset(load_source_records(source_path))
        second = build_subset(load_source_records(source_path))
        self.assertEqual(first, second)
        self.assertEqual(first[0]["source_task_id"], "math-009")
        self.assertEqual(first[-1]["source_task_id"], "math-089")

    def test_duplicate_question_and_invalid_keyword_rule_are_rejected(self) -> None:
        record = load_and_validate_tasks(DEFAULT_DATA_PATH).records[0]
        duplicate = json.loads(json.dumps(record, ensure_ascii=False))
        duplicate["id"] = "another-id"
        duplicate["source_task_id"] = "another-source-id"
        duplicate["evaluation"]["required_keywords"] = ["不应出现"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.jsonl"
            path.write_text(
                "\n".join(json.dumps(item, ensure_ascii=False) for item in (record, duplicate)),
                encoding="utf-8",
            )
            result = load_and_validate_tasks(path)
        self.assertEqual(len(result.records), 1)
        self.assertTrue(any("重复题目文本" in error for error in result.errors))
        self.assertTrue(any("exact 任务" in error for error in result.errors))


if __name__ == "__main__":
    unittest.main()


"""阶段三任务规模、平衡、重复与家族隔离测试。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from build_stage3_dataset import build_records  # noqa: E402
from task_data_v2 import DEFAULT_DATA_PATH, load_and_validate_tasks  # noqa: E402


class StageThreeTaskDataTests(unittest.TestCase):
    def test_public_dataset_matches_locked_contract(self) -> None:
        result = load_and_validate_tasks(DEFAULT_DATA_PATH)
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.records), 60)
        self.assertEqual(Counter(row["topic"] for row in result.records), Counter({
            "algebra": 12, "calculus": 12, "linear_algebra": 12,
            "probability": 12, "statistics": 12,
        }))
        self.assertEqual(Counter(row["split"] for row in result.records), Counter({
            "development": 30, "calibration": 15, "holdout": 15,
        }))
        self.assertEqual(Counter(row["task_type"] for row in result.records), Counter({
            "deterministic": 30, "concept": 15, "explanation": 15,
        }))

    def test_generator_is_deterministic(self) -> None:
        result = load_and_validate_tasks(DEFAULT_DATA_PATH)
        self.assertEqual(build_records(), result.records)

    def test_duplicate_and_family_leak_are_rejected(self) -> None:
        rows = build_records()
        # 第 2 条保持唯一 ID，用来构造 family 跨集合；第 3 条单独构造重复 ID。
        # 两个错误互不遮蔽，测试才能证明校验器分别发现了它们。
        rows[1] = {**rows[1], "split": "calibration"}
        rows[2] = {**rows[2], "id": rows[0]["id"]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            result = load_and_validate_tasks(path, enforce_dataset_contract=False)
        joined = "\n".join(result.errors)
        self.assertIn("重复任务 ID", joined)
        self.assertIn("题目家族跨越数据划分", joined)

    def test_reference_answers_pass_the_declared_automatic_layer(self) -> None:
        from evaluation_v2 import evaluate_payload_v2

        for task in build_records():
            payload = {
                "final_answer": task["verification"]["reference_answer"],
                "solution_outline": [],
                "knowledge_points": [],
                "confidence": "high",
                "needs_review": False,
                "citations": [],
            }
            result = evaluate_payload_v2(task, payload, structure_passed=True)
            if task["task_type"] == "explanation":
                self.assertTrue(result.needs_review, task["id"])
            else:
                self.assertTrue(result.answer_passed, task["id"])


if __name__ == "__main__":
    unittest.main()

"""阶段五协议封存任务的数据与泄漏边界测试。"""

from __future__ import annotations

import copy
import sys
import unittest
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from task_data_v3 import PUBLIC_FIELDS, load_and_validate_tasks, to_model_input, validate_task


class StageFiveTaskDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.validation = load_and_validate_tasks()

    def test_dataset_is_sixty_and_balanced_in_every_split(self) -> None:
        self.assertEqual([], self.validation.errors)
        self.assertEqual(60, len(self.validation.records))
        for split in ("development", "calibration", "protocol_sealed_evaluation"):
            subset = [task for task in self.validation.records if task["split"] == split]
            self.assertEqual(20, len(subset))
            self.assertEqual(Counter({topic: 4 for topic in (
                "algebra", "calculus", "linear_algebra", "probability", "statistics"
            )}), Counter(task["topic"] for task in subset))
            self.assertEqual(
                Counter({"deterministic": 10, "concept": 5, "explanation": 5}),
                Counter(task["task_type"] for task in subset),
            )

    def test_evaluation_contains_five_complete_surface_pairs(self) -> None:
        evaluation = [
            task for task in self.validation.records
            if task["split"] == "protocol_sealed_evaluation"
        ]
        pairs = {task["robustness_pair_id"] for task in evaluation if task["robustness_pair_id"]}
        self.assertEqual(5, len(pairs))
        for pair_id in pairs:
            pair = [task for task in evaluation if task["robustness_pair_id"] == pair_id]
            self.assertEqual({"original", "variant"}, {task["pair_role"] for task in pair})
            self.assertEqual(pair[0]["reference_value"], pair[1]["reference_value"])
            self.assertEqual(
                pair[0]["tool_contract"]["tool_args"],
                pair[1]["tool_contract"]["tool_args"],
            )

    def test_model_projection_contains_only_public_fields(self) -> None:
        task = self.validation.records[-1]
        projected = to_model_input(task)
        self.assertEqual(set(PUBLIC_FIELDS), set(projected))
        serialized = repr(projected)
        for private_value in (
            task["reference_value"], task["expected_source_ids"][0], task["concept_groups"]
        ):
            if private_value:
                self.assertNotIn(repr(private_value), serialized)
        for forbidden in (
            "reference_value", "concept_groups", "tool_contract", "absolute_tolerance",
            "expected_source_ids", "expected_evidence_unit_ids", "robustness_pair_id",
        ):
            self.assertNotIn(forbidden, projected)

    def test_invalid_tool_and_unknown_field_are_rejected(self) -> None:
        task = copy.deepcopy(self.validation.records[0])
        task["tool_contract"]["tool_name"] = "arbitrary_python"
        task["unexpected"] = "not allowed"
        errors = validate_task(task, 1)
        self.assertTrue(any("未知字段" in error for error in errors))
        self.assertTrue(any("冻结路由" in error for error in errors))


if __name__ == "__main__":
    unittest.main()

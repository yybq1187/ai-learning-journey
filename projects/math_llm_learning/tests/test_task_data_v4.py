"""阶段六任务、概念语法和模型输入边界测试。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from task_data_v4 import (  # noqa: E402
    DEFAULT_DATA_PATH,
    DEFAULT_GRAMMAR_PATH,
    PUBLIC_FIELDS,
    load_and_validate_tasks_v4,
    to_model_input_v4,
)


class StageSixTaskDataTests(unittest.TestCase):
    def test_dataset_is_eighty_and_balanced(self) -> None:
        result = load_and_validate_tasks_v4()
        self.assertEqual([], result.errors)
        self.assertEqual(80, len(result.records))
        self.assertEqual(5, len(result.grammars))
        counts = Counter(record["split"] for record in result.records)
        self.assertEqual({"development": 30, "calibration": 30, "protocol_sealed_evaluation": 20}, dict(counts))

    def test_evaluation_has_five_deterministic_and_five_concept_pairs(self) -> None:
        result = load_and_validate_tasks_v4()
        evaluation = [record for record in result.records if record["split"] == "protocol_sealed_evaluation"]
        pairs: dict[str, list[dict]] = {}
        for record in evaluation:
            pairs.setdefault(record["robustness_pair_id"], []).append(record)
        self.assertEqual(10, len(pairs))
        self.assertEqual(Counter({"deterministic": 5, "concept": 5}), Counter(pair[0]["task_type"] for pair in pairs.values()))
        self.assertTrue(all({item["pair_role"] for item in pair} == {"original", "variant"} for pair in pairs.values()))

    def test_model_projection_contains_only_public_fields(self) -> None:
        record = load_and_validate_tasks_v4().records[0]
        projection = to_model_input_v4(record)
        self.assertEqual(set(PUBLIC_FIELDS), set(projection))
        serialized = json.dumps(projection, ensure_ascii=False)
        for private_name in (
            "reference_value", "concept_grammar_id", "numeric_equivalence_policy",
            "tool_contract", "expected_source_ids", "robustness_pair_id",
        ):
            self.assertNotIn(private_name, serialized)

    def test_family_does_not_cross_splits_and_questions_are_new(self) -> None:
        stage6 = load_and_validate_tasks_v4().records
        families: dict[str, set[str]] = {}
        for record in stage6:
            families.setdefault(record["task_family"], set()).add(record["split"])
        self.assertTrue(all(len(splits) == 1 for splits in families.values()))
        stage5_path = PROJECT_ROOT / "data" / "math_tasks_v3.jsonl"
        stage5_questions = {
            json.loads(line)["question"] for line in stage5_path.read_text(encoding="utf-8").splitlines()
        }
        self.assertFalse(stage5_questions & {record["question"] for record in stage6})

    def test_unknown_tool_and_unknown_field_are_rejected(self) -> None:
        records = [json.loads(line) for line in DEFAULT_DATA_PATH.read_text(encoding="utf-8").splitlines()]
        records[0]["tool_contract"]["tool_name"] = "run_python"
        records[1]["private_leak"] = "x=3"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
            result = load_and_validate_tasks_v4(path, DEFAULT_GRAMMAR_PATH)
        self.assertTrue(any("工具名称" in error for error in result.errors))
        self.assertTrue(any("未知字段" in error for error in result.errors))


if __name__ == "__main__":
    unittest.main()

"""v3 Schema、本地解析器和提示词泄漏边界测试。"""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stage5_prompting import SCHEMA_PATH, render_stage5_prompt
from structured_output_v2 import parse_structured_answer_v2
from structured_output_v3 import parse_structured_answer_v3, validate_structured_answer_v3
from task_data_v3 import load_and_validate_tasks


def valid_payload(task: dict) -> dict:
    return {
        "task_id": task["task_id"], "answer_type": task["answer_type"],
        "answer_value": task["reference_value"], "short_answer": task["reference_value"],
        "explanation": "简洁说明。", "knowledge_points": ["基础概念"],
        "confidence": "medium", "needs_review": False,
        "citations": [], "tool_evidence_ids": [],
    }


class StructuredOutputV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = load_and_validate_tasks().records
        cls.task = cls.tasks[0]

    def test_valid_baseline_and_schema_use_compatible_subset(self) -> None:
        payload = valid_payload(self.task)
        self.assertEqual([], validate_structured_answer_v3(
            payload, expected_task_id=self.task["task_id"],
            expected_answer_type=self.task["answer_type"], variant="baseline_v3",
        ))
        schema_text = SCHEMA_PATH.read_text(encoding="utf-8")
        for unsupported in ("uniqueItems", "oneOf", "anyOf", "patternProperties"):
            self.assertNotIn(unsupported, schema_text)
        schema = json.loads(schema_text)
        self.assertEqual(set(schema["required"]), set(schema["properties"]))

    def test_missing_unknown_wrong_type_and_bad_citation_are_separate(self) -> None:
        payload = valid_payload(self.task)
        del payload["explanation"]
        payload["unexpected"] = True
        errors = validate_structured_answer_v3(
            payload, expected_task_id=self.task["task_id"],
            expected_answer_type=self.task["answer_type"], variant="baseline_v3",
        )
        self.assertTrue(any("缺少字段" in error for error in errors))
        self.assertTrue(any("未知字段" in error for error in errors))

        payload = valid_payload(self.task)
        payload["answer_type"] = "concept"
        payload["citations"] = [{"source_id": "known", "evidence_unit_id": "wrong", "supports": "answer"}]
        errors = validate_structured_answer_v3(
            payload, expected_task_id=self.task["task_id"],
            expected_answer_type=self.task["answer_type"], variant="retrieval_v3",
            provided_units_by_source={"known": ["known#u1"]},
        )
        self.assertTrue(any("任务契约" in error for error in errors))
        self.assertTrue(any("未由该 source" in error for error in errors))
        self.assertTrue(any("supports 无效" in error for error in errors))

    def test_variant_tool_and_unit_relationships_are_enforced(self) -> None:
        payload = valid_payload(self.task)
        payload["citations"] = [{
            "source_id": "source-a", "evidence_unit_id": "source-a#u1", "supports": "short_answer"
        }]
        payload["tool_evidence_ids"] = ["tool-current"]
        self.assertEqual([], validate_structured_answer_v3(
            payload, expected_task_id=self.task["task_id"], expected_answer_type=self.task["answer_type"],
            variant="retrieval_tool_v3", provided_units_by_source={"source-a": ["source-a#u1"]},
            allowed_tool_evidence_ids=["tool-current"],
        ))
        payload["tool_evidence_ids"] = ["tool-other"]
        errors = validate_structured_answer_v3(
            payload, expected_task_id=self.task["task_id"], expected_answer_type=self.task["answer_type"],
            variant="retrieval_tool_v3", provided_units_by_source={"source-a": ["source-a#u1"]},
            allowed_tool_evidence_ids=["tool-current"],
        )
        self.assertTrue(any("恰好引用" in error for error in errors))

    def test_prompt_exposes_no_evaluation_fields_or_tool_before_call(self) -> None:
        rendered = render_stage5_prompt(self.task, "baseline_v3")
        for forbidden in (
            self.task["reference_value"], self.task["expected_source_ids"][0],
            "concept_groups", "tool_contract", "absolute_tolerance", "robustness_pair_id",
        ):
            self.assertNotIn(str(forbidden), rendered.user_prompt)
        context = [{
            "source_id": "source-a", "title": "资料", "score": 1.0,
            "evidence_units": [
                {"evidence_unit_id": "source-a#u1", "text_zh": "中文", "text_en": "English"},
                {"evidence_unit_id": "source-a#u2", "text_zh": "补充", "text_en": "More"},
            ],
        }]
        rag = render_stage5_prompt(self.task, "retrieval_v3", contexts=context)
        self.assertIn("source-a#u1", rag.user_prompt)
        self.assertNotIn("result_value", rag.user_prompt)

    def test_v2_and_v3_parsers_do_not_accept_each_others_contract(self) -> None:
        payload = valid_payload(self.task)
        raw = json.dumps(payload, ensure_ascii=False)
        v3 = parse_structured_answer_v3(
            raw, expected_task_id=self.task["task_id"], expected_answer_type=self.task["answer_type"],
            variant="baseline_v3",
        )
        self.assertTrue(v3.passed)
        v2 = parse_structured_answer_v2(
            raw, expected_task_id=self.task["task_id"], variant="baseline_v2",
        )
        self.assertFalse(v2.passed)


if __name__ == "__main__":
    unittest.main()

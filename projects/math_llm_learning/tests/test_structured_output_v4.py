"""阶段六 Schema、解析器、Prompt 与泄漏边界测试。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stage5_evidence import load_and_validate_evidence_units, units_by_source  # noqa: E402
from stage6_prompting import SCHEMA_PATH, render_stage6_prompt  # noqa: E402
from stage5_retrieval import load_stage5_retrieval_components  # noqa: E402
from stage5_evidence import retrieve_with_evidence  # noqa: E402
from structured_output_v3 import parse_structured_answer_v3  # noqa: E402
from structured_output_v4 import parse_structured_answer_v4, validate_structured_answer_v4  # noqa: E402
from task_data_v4 import load_and_validate_tasks_v4  # noqa: E402


class StructuredOutputV4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.task = next(task for task in load_and_validate_tasks_v4().records if task["split"] == "protocol_sealed_evaluation")
        index, evidence = load_stage5_retrieval_components()
        cls.contexts = retrieve_with_evidence(index, cls.task["question"], evidence, 3)
        cls.provided = {context["source_id"]: [unit["evidence_unit_id"] for unit in context["evidence_units"]] for context in cls.contexts}

    def _payload(self) -> dict:
        return {
            "task_id": self.task["task_id"], "answer_type": self.task["answer_type"],
            "answer_value": self.task["reference_value"], "short_answer": self.task["reference_value"],
            "explanation": "人工结构测试", "knowledge_points": ["测试"], "confidence": "medium",
            "needs_review": False, "citations": [], "tool_evidence_ids": [],
        }

    def test_valid_baseline_and_schema_use_compatible_subset(self) -> None:
        payload = self._payload()
        errors = validate_structured_answer_v4(payload, expected_task_id=self.task["task_id"], expected_answer_type=self.task["answer_type"], variant="baseline_v4")
        self.assertEqual([], errors)
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        serialized = json.dumps(schema)
        for unsupported in ("uniqueItems", "oneOf", "anyOf", "patternProperties"):
            self.assertNotIn(unsupported, serialized)

    def test_missing_unknown_wrong_type_and_bad_citation_are_separate(self) -> None:
        payload = self._payload()
        del payload["explanation"]
        payload["unknown"] = True
        errors = validate_structured_answer_v4(payload, expected_task_id=self.task["task_id"], expected_answer_type=self.task["answer_type"], variant="baseline_v4")
        self.assertTrue(any("缺少字段" in error for error in errors))
        self.assertTrue(any("未知字段" in error for error in errors))
        payload = self._payload()
        payload["answer_type"] = "concept"
        payload["citations"] = [{"source_id": "unknown", "evidence_unit_id": "unknown#u1", "supports": "answer_value"}]
        errors = validate_structured_answer_v4(payload, expected_task_id=self.task["task_id"], expected_answer_type=self.task["answer_type"], variant="baseline_v4")
        self.assertTrue(any("任务契约" in error for error in errors))
        self.assertTrue(any("未提供" in error for error in errors))

    def test_variant_tool_and_unit_relationships_are_enforced(self) -> None:
        payload = self._payload()
        source = next(iter(self.provided))
        unit = self.provided[source][0]
        payload["citations"] = [{"source_id": source, "evidence_unit_id": unit, "supports": "answer_value"}]
        payload["tool_evidence_ids"] = ["evidence-1"]
        errors = validate_structured_answer_v4(payload, expected_task_id=self.task["task_id"], expected_answer_type=self.task["answer_type"], variant="retrieval_tool_v4", provided_units_by_source=self.provided, allowed_tool_evidence_ids=["evidence-1"])
        self.assertEqual([], errors)
        payload["citations"][0]["evidence_unit_id"] = "wrong#u1"
        errors = validate_structured_answer_v4(payload, expected_task_id=self.task["task_id"], expected_answer_type=self.task["answer_type"], variant="retrieval_tool_v4", provided_units_by_source=self.provided, allowed_tool_evidence_ids=["evidence-1"])
        self.assertTrue(any("未由该 source" in error for error in errors))

    def test_prompt_exposes_no_private_evaluation_fields(self) -> None:
        prompt = render_stage6_prompt(self.task, "baseline_v4")
        text = prompt.system_prompt + prompt.user_prompt
        for field in ("reference_value", "concept_grammar_id", "numeric_equivalence_policy", "tool_contract", "expected_source_ids"):
            self.assertNotIn(field, text)

    def test_v3_and_v4_parsers_are_independent(self) -> None:
        payload = self._payload()
        raw = json.dumps(payload, ensure_ascii=False)
        v4 = parse_structured_answer_v4(raw, expected_task_id=self.task["task_id"], expected_answer_type=self.task["answer_type"], variant="baseline_v4")
        self.assertTrue(v4.passed)
        v3 = parse_structured_answer_v3(raw, expected_task_id=self.task["task_id"], expected_answer_type=self.task["answer_type"], variant="baseline_v3")
        self.assertTrue(any("supports" not in error for error in v3.errors) or v3.passed)
        self.assertNotEqual(type(v3), type(v4))


if __name__ == "__main__":
    unittest.main()

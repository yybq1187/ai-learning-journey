"""测试阶段四回答契约、提示词隔离和工具契约数据。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stage4_prompting import render_stage4_prompt  # noqa: E402
from structured_output_v2 import parse_structured_answer_v2  # noqa: E402


class StageFourContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task = {
            "id": "task-1",
            "topic": "algebra",
            "difficulty": "basic",
            "task_type": "deterministic",
            "question": "求 x+1=0。",
            "verification": {"reference_answer": "x=-1"},
            "expected_source_ids": ["source-secret"],
        }
        self.base_answer = {
            "task_id": "task-1",
            "short_answer": "x=-1",
            "explanation": "移项得到 x=-1。",
            "knowledge_points": ["一元一次方程"],
            "confidence": "high",
            "needs_review": False,
            "citations": [],
            "tool_evidence_ids": [],
        }

    def test_valid_baseline_and_variant_specific_restrictions(self) -> None:
        valid = parse_structured_answer_v2(
            json.dumps(self.base_answer, ensure_ascii=False),
            expected_task_id="task-1",
            variant="baseline_v2",
        )
        self.assertTrue(valid.passed)

        invalid = dict(self.base_answer, citations=["unknown"], tool_evidence_ids=["e-1"])
        parsed = parse_structured_answer_v2(
            json.dumps(invalid, ensure_ascii=False),
            expected_task_id="task-1",
            variant="baseline_v2",
        )
        self.assertFalse(parsed.passed)
        self.assertGreaterEqual(len(parsed.errors), 2)

    def test_tool_variant_requires_exact_provided_evidence(self) -> None:
        answer = dict(self.base_answer, citations=["s-1"], tool_evidence_ids=["e-1"])
        parsed = parse_structured_answer_v2(
            json.dumps(answer, ensure_ascii=False),
            expected_task_id="task-1",
            variant="retrieval_tool_v2",
            allowed_source_ids=["s-1"],
            allowed_tool_evidence_ids=["e-1"],
        )
        self.assertTrue(parsed.passed)
        answer["tool_evidence_ids"] = []
        missing = parse_structured_answer_v2(
            json.dumps(answer, ensure_ascii=False),
            expected_task_id="task-1",
            variant="retrieval_tool_v2",
            allowed_source_ids=["s-1"],
            allowed_tool_evidence_ids=["e-1"],
        )
        self.assertFalse(missing.passed)

    def test_missing_extra_and_wrong_types_are_rejected(self) -> None:
        payload = dict(self.base_answer)
        del payload["short_answer"]
        payload["extra"] = "unexpected"
        parsed = parse_structured_answer_v2(
            json.dumps(payload, ensure_ascii=False),
            expected_task_id="task-1",
            variant="baseline_v2",
        )
        self.assertTrue(any("缺少字段" in error for error in parsed.errors))
        self.assertTrue(any("未定义字段" in error for error in parsed.errors))

    def test_prompt_never_contains_reference_or_expected_source(self) -> None:
        rendered = render_stage4_prompt(self.task, "baseline_v2")
        combined = rendered.system_prompt + rendered.user_prompt
        self.assertNotIn("x=-1", combined)
        self.assertNotIn("source-secret", combined)
        self.assertIn("short_answer", combined)

    def test_retrieval_and_tool_prompts_only_expose_public_evidence(self) -> None:
        contexts = [{
            "source_id": "s-1", "title": "标题", "score": 1.0, "snippet": "摘要",
            "text_zh": "资料", "text_en": "source", "source_title": "Book",
            "license_url": "not-needed-in-prompt",
        }]
        evidence = {
            "evidence_id": "e-1", "task_id": "task-1", "tool_name": "demo",
            "status": "success", "normalized_input": {"x": 1}, "result_text": "结果",
            "result_value": "1", "assumptions": [], "sanitized_error": "not-public",
        }
        rendered = render_stage4_prompt(
            self.task, "retrieval_tool_v2", contexts=contexts, tool_evidence=evidence
        )
        self.assertIn("s-1", rendered.user_prompt)
        self.assertIn("e-1", rendered.user_prompt)
        self.assertNotIn("not-needed-in-prompt", rendered.user_prompt)
        self.assertNotIn("not-public", rendered.user_prompt)

    def test_tool_contract_file_covers_holdout_exactly(self) -> None:
        contracts = json.loads(
            (PROJECT_ROOT / "data" / "stage4_tool_contracts.json").read_text(encoding="utf-8")
        )
        holdout_ids = {
            json.loads(line)["id"]
            for line in (PROJECT_ROOT / "data" / "splits" / "math_tasks_v2_holdout.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        }
        self.assertEqual({item["task_id"] for item in contracts}, holdout_ids)
        applicable = [item for item in contracts if item["tool_applicable"]]
        self.assertEqual(len(applicable), 5)
        self.assertEqual(
            {item["tool_name"] for item in applicable},
            {
                "solve_linear_equation", "differentiate_expression", "dot_product",
                "finite_uniform_probability", "weighted_mean",
            },
        )


if __name__ == "__main__":
    unittest.main()

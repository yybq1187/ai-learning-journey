"""统一数学值与预注册概念语法的核心边界测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluation_v4 import (  # noqa: E402
    automatic_decision_coverage_v4,
    canonicalize_equation,
    canonicalize_numeric,
    evaluate_typed_answer_v4,
)
from build_evaluation_v4_regression import build_cases, run_cases  # noqa: E402
from task_data_v4 import load_and_validate_tasks_v4  # noqa: E402


def payload(task: dict, answer: str, *, confidence: str = "medium") -> dict:
    return {
        "task_id": task["task_id"], "answer_type": task["answer_type"],
        "answer_value": answer, "short_answer": answer, "explanation": answer,
        "knowledge_points": ["测试"], "confidence": confidence, "needs_review": False,
        "citations": [], "tool_evidence_ids": [],
    }


class EvaluationV4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        loaded = load_and_validate_tasks_v4()
        cls.tasks = loaded.records
        cls.grammars = loaded.grammars

    def _task(self, *, split: str = "protocol_sealed_evaluation", topic: str, task_type: str) -> dict:
        return next(task for task in self.tasks if task["split"] == split and task["topic"] == topic and task["task_type"] == task_type)

    def test_fraction_decimal_bridge_is_exact(self) -> None:
        task = self._task(topic="statistics", task_type="deterministic")
        result = evaluate_typed_answer_v4(task, payload(task, "7/2"), structure_passed=True, grammars=self.grammars)
        self.assertEqual("passed", result.automatic_status)
        self.assertTrue(result.cross_representation_bridge_used)
        self.assertEqual("7/2", result.canonical_value["exact_fraction"])
        wrong = evaluate_typed_answer_v4(task, payload(task, "3.5001"), structure_passed=True, grammars=self.grammars)
        self.assertEqual("failed", wrong.automatic_status)

    def test_fraction_rejects_zero_denominator_nonfinite_and_code(self) -> None:
        for value in ("1/0", "NaN", "Infinity", "__import__('os')"):
            canonical, _ = canonicalize_numeric(value, "rational")
            self.assertEqual("rejected", canonical.status, value)

    def test_equation_fullwidth_prefix_and_wrong_variable(self) -> None:
        canonical = canonicalize_equation("解为 x＝3。", ["x"])
        self.assertEqual("parsed", canonical.status)
        self.assertEqual("3", canonical.exact_fraction)
        wrong = canonicalize_equation("y=3", ["x"])
        self.assertEqual("rejected", wrong.status)
        self.assertIn("未声明变量", wrong.rejection_reason)

    def test_symbolic_equivalence_and_unsafe_expression(self) -> None:
        task = self._task(topic="calculus", task_type="deterministic")
        equivalent = evaluate_typed_answer_v4(task, payload(task, "6x^5"), structure_passed=True, grammars=self.grammars)
        self.assertEqual("passed", equivalent.automatic_status)
        unsafe = evaluate_typed_answer_v4(task, payload(task, "x.__class__"), structure_passed=True, grammars=self.grammars)
        self.assertEqual("needs_review", unsafe.automatic_status)

    def test_concept_all_required_passes_forbidden_fails_and_partial_abstains(self) -> None:
        task = self._task(topic="calculus", task_type="concept")
        good = payload(task, "函数在该点可导，因此在该点连续。")
        passed = evaluate_typed_answer_v4(task, good, structure_passed=True, grammars=self.grammars)
        self.assertEqual("passed", passed.automatic_status)
        forbidden = payload(task, "连续一定可导，所以可导推出连续。")
        failed = evaluate_typed_answer_v4(task, forbidden, structure_passed=True, grammars=self.grammars)
        self.assertEqual("failed", failed.automatic_status)
        partial = payload(task, "函数在该点可导。")
        abstained = evaluate_typed_answer_v4(task, partial, structure_passed=True, grammars=self.grammars)
        self.assertEqual("needs_review", abstained.automatic_status)
        self.assertFalse(abstained.automatic_decision_made)

    def test_negated_required_concept_abstains(self) -> None:
        task = self._task(topic="calculus", task_type="concept")
        result = evaluate_typed_answer_v4(
            task, payload(task, "函数可导，但不需要在该点连续。"), structure_passed=True, grammars=self.grammars,
        )
        self.assertEqual("needs_review", result.automatic_status)
        self.assertIn("continuous", result.negated_concept_mentions)

    def test_explanation_never_becomes_auto_approved(self) -> None:
        task = self._task(split="development", topic="probability", task_type="explanation")
        answer = "互斥表示不能同时发生；独立表示不相互影响。"
        result = evaluate_typed_answer_v4(task, payload(task, answer), structure_passed=True, grammars=self.grammars)
        self.assertEqual("needs_review", result.automatic_status)
        self.assertEqual("not_manually_reviewed", result.explanation_review_status)

    def test_coverage_uses_only_structure_successes(self) -> None:
        rows = [
            {"structure_passed": True, "automatic_decision_made": True},
            {"structure_passed": True, "automatic_decision_made": False},
            {"structure_passed": False, "automatic_decision_made": False},
        ]
        self.assertEqual({"numerator": 1, "denominator": 2, "ratio": 0.5}, automatic_decision_coverage_v4(rows))

    def test_artificial_regression_has_exactly_120_cases(self) -> None:
        cases = build_cases()
        self.assertEqual(120, len(cases))
        report = run_cases(cases)
        self.assertEqual(120, report["matched_count"])
        self.assertEqual(0, report["model_calls"])
        self.assertIn("不代表真实模型表现", report["scope"])


if __name__ == "__main__":
    unittest.main()

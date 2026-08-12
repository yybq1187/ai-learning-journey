"""阶段五类型化评测器、引用分层与离线回归测试。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from build_evaluation_v3_regression import FIXTURE_PATH, build_cases, run_cases
from evaluation_v3 import automatic_decision_coverage, evaluate_citations_v3, evaluate_typed_answer_v3
from task_data_v3 import load_and_validate_tasks


def payload(task: dict, answer: str, confidence: str = "medium", review: bool = False) -> dict:
    return {
        "task_id": task["task_id"], "answer_type": task["answer_type"],
        "answer_value": answer, "short_answer": answer, "explanation": answer,
        "knowledge_points": ["测试"], "confidence": confidence, "needs_review": review,
        "citations": [], "tool_evidence_ids": [],
    }


class EvaluationV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = load_and_validate_tasks().records

    def _task(self, answer_type: str) -> dict:
        return next(task for task in self.tasks if task["answer_type"] == answer_type)

    def test_equation_prefix_fullwidth_and_wrong_variable(self) -> None:
        task = self._task("equation_solution")
        passed = evaluate_typed_answer_v3(task, payload(task, "解为 3。"), structure_passed=True)
        self.assertEqual("passed", passed.automatic_status)
        wrong = evaluate_typed_answer_v3(task, payload(task, "y=3", "high"), structure_passed=True)
        self.assertEqual("failed", wrong.automatic_status)
        self.assertTrue(wrong.high_confidence_failure)

    def test_fraction_decimal_symbolic_and_unsafe_expression(self) -> None:
        rational = self._task("rational")
        self.assertEqual("passed", evaluate_typed_answer_v3(
            rational, payload(rational, "-4/2"), structure_passed=True
        ).automatic_status)
        decimal = self._task("decimal")
        self.assertEqual("passed", evaluate_typed_answer_v3(
            decimal, payload(decimal, "6/2"), structure_passed=True
        ).automatic_status)
        symbolic = self._task("symbolic_expression")
        self.assertEqual("passed", evaluate_typed_answer_v3(
            symbolic, payload(symbolic, "3x^2"), structure_passed=True
        ).automatic_status)
        unsafe = evaluate_typed_answer_v3(
            symbolic, payload(symbolic, "x.__class__"), structure_passed=True
        )
        self.assertEqual("needs_review", unsafe.automatic_status)
        self.assertFalse(unsafe.automatic_decision_made)

    def test_concept_groups_do_not_claim_explanation_rigor(self) -> None:
        task = self._task("concept")
        answer = "；".join(group["accepted_forms"][0] for group in task["concept_groups"])
        result = evaluate_typed_answer_v3(task, payload(task, answer), structure_passed=True)
        self.assertEqual("passed", result.automatic_status)
        self.assertEqual("not_manually_reviewed", result.explanation_review_status)
        partial = evaluate_typed_answer_v3(
            task, payload(task, task["concept_groups"][0]["accepted_forms"][0]), structure_passed=True
        )
        self.assertEqual("failed", partial.automatic_status)

    def test_citation_dimensions_remain_separate(self) -> None:
        citation_payload = {"citations": [{
            "source_id": "source-a", "evidence_unit_id": "source-a#u1", "supports": "short_answer"
        }]}
        good = evaluate_citations_v3(
            citation_payload, variant="retrieval_v3",
            all_units_by_source={"source-a": ["source-a#u1", "source-a#u2"]},
            retrieved_source_ids=["source-a"], provided_unit_ids=["source-a#u1", "source-a#u2"],
            expected_source_ids=["source-a"], expected_unit_ids=["source-a#u2"],
        )
        self.assertTrue(good.citation_source_known)
        self.assertTrue(good.citation_unit_belongs_to_source)
        self.assertTrue(good.citation_expected_relevant)
        bad = evaluate_citations_v3(
            citation_payload, variant="retrieval_v3",
            all_units_by_source={"source-a": ["source-a#u1"]},
            retrieved_source_ids=["source-b"], provided_unit_ids=[], expected_source_ids=[],
        )
        self.assertTrue(bad.citation_source_known)
        self.assertFalse(bad.citation_source_retrieved)
        self.assertFalse(bad.citation_unit_provided)

    def test_artificial_regression_has_at_least_sixty_and_all_match(self) -> None:
        cases = build_cases()
        self.assertGreaterEqual(len(cases), 60)
        summary = run_cases(cases)
        self.assertEqual(summary["case_count"], summary["matched_count"])
        self.assertEqual(0, summary["model_calls"])
        self.assertIn("不代表真实模型表现", summary["scope"])


if __name__ == "__main__":
    unittest.main()

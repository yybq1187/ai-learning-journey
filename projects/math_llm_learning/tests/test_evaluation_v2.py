"""阶段三评测器的正例、反例与安全边界回归测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluation_v2 import evaluate_payload_v2, parse_safe_number  # noqa: E402
from symbolic_verification import check_symbolic_equivalence  # noqa: E402


def _payload(answer: str, confidence: str = "high") -> dict:
    return {
        "final_answer": answer,
        "solution_outline": [],
        "knowledge_points": [],
        "confidence": confidence,
        "needs_review": False,
        "citations": [],
    }


class SafeNumberTests(unittest.TestCase):
    def test_fraction_and_decimal_are_parsed_without_eval(self) -> None:
        self.assertEqual(str(parse_safe_number("答案：1/4。")), "1/4")
        self.assertEqual(str(parse_safe_number("0.25")), "0.25")

    def test_division_by_zero_and_code_are_rejected(self) -> None:
        self.assertIsNone(parse_safe_number("1/0"))
        self.assertIsNone(parse_safe_number("__import__('os')"))


class RestrictedSymbolicTests(unittest.TestCase):
    def test_equivalent_forms_and_derivative_prefix(self) -> None:
        self.assertEqual(check_symbolic_equivalence("2x^1", "2*x", allowed_symbols=["x"]).status, "equivalent")
        self.assertEqual(check_symbolic_equivalence("f'(x)=2x。", "2*x", allowed_symbols=["x"]).status, "equivalent")

    def test_wrong_expression_is_not_equivalent(self) -> None:
        self.assertEqual(check_symbolic_equivalence("2*x+1", "2*x", allowed_symbols=["x"]).status, "not_equivalent")

    def test_unknown_name_and_attribute_are_not_executed(self) -> None:
        self.assertIn(check_symbolic_equivalence("z+1", "x+1", allowed_symbols=["x"]).status, {"unsupported", "unsafe"})
        self.assertEqual(check_symbolic_equivalence("x.__class__", "x", allowed_symbols=["x"]).status, "unsafe")

    def test_complexity_guard_acts_before_parser(self) -> None:
        expression = "x" + "^2" * 20
        self.assertEqual(check_symbolic_equivalence(expression, "x", allowed_symbols=["x"]).status, "timeout")


class EvaluationV2Tests(unittest.TestCase):
    def test_punctuation_is_normalizable(self) -> None:
        task = {"verification": {"method": "exact", "reference_answer": "x=3", "allowed_equivalent_forms": []}}
        result = evaluate_payload_v2(task, _payload("x=3。"), structure_passed=True)
        self.assertTrue(result.answer_passed)
        self.assertEqual(result.surface_status, "normalizable")

    def test_numeric_equivalence_has_evidence(self) -> None:
        task = {"verification": {"method": "numeric", "reference_answer": "1/4", "tolerance": "0"}}
        result = evaluate_payload_v2(task, _payload("0.25"), structure_passed=True)
        self.assertTrue(result.answer_passed)
        self.assertEqual(result.surface_status, "numerically_equivalent")
        self.assertEqual(result.evidence[0]["layer"], "numeric")

    def test_concept_group_accepts_synonym_and_returns_snippet(self) -> None:
        task = {"verification": {
            "method": "concept",
            "reference_answer": "存在一组不全为零的系数使线性组合为零。",
            "concept_groups": [
                {"group_id": "coefficient", "alternatives": ["不全为零", "非零系数", "非平凡系数"]},
                {"group_id": "zero_sum", "alternatives": ["线性组合为零", "组合等于零向量"]},
            ],
        }}
        payload = _payload("可取非平凡系数，使组合等于零向量。")
        result = evaluate_payload_v2(task, payload, structure_passed=True)
        self.assertTrue(result.answer_passed)
        self.assertEqual(result.matched_concept_groups, ["coefficient", "zero_sum"])
        self.assertTrue(all(item.get("snippet") for item in result.evidence))

    def test_explanation_never_becomes_fully_auto_approved(self) -> None:
        task = {"verification": {
            "method": "review",
            "reference_answer": "连续且可导。",
            "concept_groups": [{"group_id": "continuous", "alternatives": ["连续"]}],
        }}
        result = evaluate_payload_v2(task, _payload("函数连续。"), structure_passed=True)
        self.assertIsNone(result.answer_passed)
        self.assertTrue(result.needs_review)
        self.assertIn("explanation_not_manually_reviewed", result.error_types)

    def test_unknown_retrieval_citation_is_reported(self) -> None:
        task = {"verification": {"method": "exact", "reference_answer": "4", "allowed_equivalent_forms": []}}
        payload = _payload("4")
        payload["citations"] = [{"source_id": "unknown", "claim": "..."}]
        result = evaluate_payload_v2(
            task, payload, structure_passed=True, variant="retrieval", allowed_source_ids=["known"]
        )
        self.assertFalse(result.citation_id_valid)
        self.assertIn("citation_unknown", result.error_types)


if __name__ == "__main__":
    unittest.main()

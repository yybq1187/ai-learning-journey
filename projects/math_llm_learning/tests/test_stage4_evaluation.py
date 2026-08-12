"""测试阶段四分层评测不会混淆结构、答案、引用和工具证据。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stage4_evaluation import evaluate_stage4_payload  # noqa: E402
from stage4_workflow import load_fixed_evaluation_tasks  # noqa: E402


def payload(task_id: str, answer: str, citations=None, evidence_ids=None, confidence="high"):
    return {
        "task_id": task_id,
        "short_answer": answer,
        "explanation": "这是用于测试评测层的简短说明。",
        "knowledge_points": ["测试"],
        "confidence": confidence,
        "needs_review": False,
        "citations": citations or [],
        "tool_evidence_ids": evidence_ids or [],
    }


class StageFourEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = {task["id"]: task for task in load_fixed_evaluation_tasks()}

    def test_citation_checks_are_separate(self) -> None:
        task = self.tasks["s3-algebra-10"]
        result = evaluate_stage4_payload(
            task,
            payload(task["id"], "x=2", ["known-but-not-retrieved"]),
            structure_passed=True,
            variant="retrieval_v2",
            known_source_ids=["known-but-not-retrieved", "expected"],
            retrieved_source_ids=["other"],
            expected_source_ids=["expected"],
        )
        self.assertTrue(result.short_answer_passed)
        self.assertTrue(result.citation_known)
        self.assertFalse(result.citation_retrieved)
        self.assertFalse(result.citation_expected_relevant)
        self.assertIn("citation_not_retrieved", result.error_types)

    def test_tool_consistency_uses_actual_tool_result(self) -> None:
        task = self.tasks["s3-probability-10"]
        evidence = {
            "evidence_id": "tool-1", "status": "success", "result_value": "1/3",
        }
        correct = evaluate_stage4_payload(
            task,
            payload(task["id"], "2/6", ["s"], ["tool-1"]),
            structure_passed=True,
            variant="retrieval_tool_v2",
            known_source_ids=["s"], retrieved_source_ids=["s"], expected_source_ids=["s"],
            tool_evidence=evidence,
        )
        self.assertTrue(correct.tool_execution_passed)
        self.assertTrue(correct.tool_answer_consistent)
        self.assertTrue(correct.tool_evidence_id_valid)

        wrong = evaluate_stage4_payload(
            task,
            payload(task["id"], "1/2", ["s"], ["tool-1"]),
            structure_passed=True,
            variant="retrieval_tool_v2",
            known_source_ids=["s"], retrieved_source_ids=["s"], expected_source_ids=["s"],
            tool_evidence=evidence,
        )
        self.assertFalse(wrong.tool_answer_consistent)
        self.assertIn("tool_answer_mismatch", wrong.error_types)

    def test_high_confidence_failure_and_review_boundary_remain_visible(self) -> None:
        task = self.tasks["s3-linear-algebra-10"]
        result = evaluate_stage4_payload(
            task,
            payload(task["id"], "99", confidence="high"),
            structure_passed=True,
            variant="baseline_v2",
            known_source_ids=[],
        )
        self.assertFalse(result.short_answer_passed)
        self.assertTrue(result.high_confidence_failure)
        self.assertEqual(result.explanation_review_status, "not_manually_reviewed")


if __name__ == "__main__":
    unittest.main()

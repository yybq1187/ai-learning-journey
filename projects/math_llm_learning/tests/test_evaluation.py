"""检验答案规范化、关键词证据、错误分类和离线报告。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluation import ERROR_TYPES, evaluate_response, normalize_exact_text  # noqa: E402
from run_offline_evaluation import render_markdown, run_offline_evaluation, write_reports  # noqa: E402
from structured_output import parse_structured_answer  # noqa: E402
from task_data import DEFAULT_DATA_PATH, load_and_validate_tasks  # noqa: E402


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = {record["id"]: record for record in load_and_validate_tasks(DEFAULT_DATA_PATH).records}

    def test_exact_normalization_handles_nfkc_case_and_whitespace_only(self) -> None:
        self.assertEqual(normalize_exact_text(" Ｘ ＝ ３ "), "x=3")
        self.assertNotEqual(normalize_exact_text("2x"), normalize_exact_text("2x^1"))

    def test_keyword_check_exposes_matches_missing_and_no_manual_review(self) -> None:
        raw = '{"task_id":"s2-task-002","final_answer":"平方项非负",' \
              '"solution_outline":["观察平方"],"knowledge_points":["非负性"],' \
              '"confidence":"high","needs_review":false,"citations":[]}'
        parsed = parse_structured_answer(raw, "s2-task-002")
        result = evaluate_response(self.tasks["s2-task-002"], "success", parsed, "baseline")
        self.assertEqual(result.matched_keywords, ["非负"])
        self.assertEqual(result.missing_keywords, ["正"])
        self.assertTrue(result.high_confidence_failure)
        self.assertIn("explanation_not_manually_reviewed", result.error_types)

    def test_schema_and_answer_errors_can_be_reported_together(self) -> None:
        raw = '{"task_id":"s2-task-001","final_answer":"x=9",' \
              '"solution_outline":["错误计算"],"knowledge_points":["方程"],' \
              '"confidence":"medium","needs_review":false,"citations":[],"extra":true}'
        parsed = parse_structured_answer(raw, "s2-task-001")
        self.assertIsNotNone(parsed.answer)
        result = evaluate_response(self.tasks["s2-task-001"], "success", parsed, "baseline")
        self.assertEqual(result.error_types, ["schema_error", "exact_answer_mismatch"])

    def test_taxonomy_is_exact_and_offline_cases_all_match(self) -> None:
        self.assertEqual(ERROR_TYPES, {
            "api_error", "empty_response", "json_parse_error", "schema_error",
            "exact_answer_mismatch", "required_keyword_missing",
            "high_confidence_automatic_failure", "model_requested_review",
            "citation_missing", "citation_unknown", "explanation_not_manually_reviewed",
        })
        report = run_offline_evaluation()
        self.assertEqual(report["case_count"], 12)
        self.assertEqual(report["expectation_matched_count"], 12)
        markdown = render_markdown(report)
        self.assertIn("全部由我人工编写", markdown)
        self.assertIn("没有调用任何模型", markdown)
        with tempfile.TemporaryDirectory() as directory:
            json_path = Path(directory) / "report.json"
            markdown_path = Path(directory) / "report.md"
            write_reports(report, json_path, markdown_path)
            self.assertTrue(json_path.is_file())
            self.assertTrue(markdown_path.is_file())


if __name__ == "__main__":
    unittest.main()

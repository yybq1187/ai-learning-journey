"""检验结构化回答的成功路径、常见失败和离线检查报告。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from run_offline_structure_check import DEFAULT_FIXTURE_PATH, load_fixture_cases, run_checks, write_outputs  # noqa: E402
from prompting import load_prompt_template  # noqa: E402
from structured_output import ALLOWED_CONFIDENCE, REQUIRED_FIELDS, parse_structured_answer  # noqa: E402


class StructuredOutputTests(unittest.TestCase):
    def test_json_schema_and_local_validator_share_core_contract(self) -> None:
        schema = load_prompt_template().output_schema
        self.assertEqual(set(schema["required"]), REQUIRED_FIELDS)
        self.assertEqual(set(schema["properties"]["confidence"]["enum"]), ALLOWED_CONFIDENCE)

    def test_all_offline_cases_match_their_expected_result(self) -> None:
        cases = load_fixture_cases(DEFAULT_FIXTURE_PATH)
        observed = [parse_structured_answer(case["raw_response"], case["task_id"]).passed for case in cases]
        self.assertEqual(observed, [case["expected_valid"] for case in cases])

    def test_valid_citation_requires_an_explicit_allowed_source(self) -> None:
        response = json.dumps({
            "task_id": "s2-task-001",
            "final_answer": "示例答案",
            "solution_outline": ["示例步骤"],
            "knowledge_points": ["示例知识点"],
            "confidence": "medium",
            "needs_review": False,
            "citations": [{"source_id": "source-001", "claim": "示例依据"}],
        }, ensure_ascii=False)
        rejected = parse_structured_answer(response, "s2-task-001")
        accepted = parse_structured_answer(response, "s2-task-001", allowed_source_ids={"source-001"})
        self.assertFalse(rejected.passed)
        self.assertTrue(accepted.passed)

    def test_plain_explanation_around_json_is_not_silently_guessed(self) -> None:
        result = parse_structured_answer('回答如下：{"task_id":"s2-task-001"}', "s2-task-001")
        self.assertFalse(result.passed)
        self.assertIn("JSON 解析失败", result.errors[0])

    def test_offline_runner_writes_auditable_outputs(self) -> None:
        report, preview = run_checks()
        self.assertEqual(report["expectation_matched_count"], report["case_count"])
        self.assertIn("没有发起模型调用", preview)
        self.assertNotIn("reference_answer", preview)
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "report.json"
            preview_path = Path(directory) / "preview.md"
            write_outputs(report, preview, report_path, preview_path)
            self.assertTrue(report_path.is_file())
            self.assertTrue(preview_path.is_file())


if __name__ == "__main__":
    unittest.main()

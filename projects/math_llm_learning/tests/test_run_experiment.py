"""检验 dry-run、真实模式开关和恢复行为，不发起网络请求。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_api import CallResult  # noqa: E402
from run_experiment import build_experiment_items, dry_run_summary, execute_items  # noqa: E402
from run_logging import load_run_records  # noqa: E402
from settings import load_settings  # noqa: E402
from task_data import DEFAULT_DATA_PATH, load_and_validate_tasks  # noqa: E402


VALID_RESPONSE = json.dumps({
    "task_id": "s2-task-001",
    "final_answer": "x=3",
    "solution_outline": ["两边同除以 2"],
    "knowledge_points": ["一元一次方程"],
    "confidence": "high",
    "needs_review": False,
    "citations": [],
}, ensure_ascii=False)


class FakeResponses:
    def __init__(self) -> None:
        self.call_count = 0

    def create(self, **kwargs):
        self.call_count += 1
        return SimpleNamespace(
            output_text=VALID_RESPONSE,
            usage=SimpleNamespace(input_tokens=20, output_tokens=10, total_tokens=30),
            _request_id=f"fake-{self.call_count}",
        )


class RunExperimentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = load_and_validate_tasks(DEFAULT_DATA_PATH).records[0]
        self.items = build_experiment_items([self.record], "baseline")
        self.settings = load_settings(environ={
            "MATH_LLM_API_KEY": "test-key",
            "MATH_LLM_MODEL": "fake-model",
        })

    def test_dry_run_builds_plan_without_client(self) -> None:
        summary = dry_run_summary(self.items, self.settings, "dry-test", "codex_cli")
        self.assertEqual(summary["planned_call_count"], 1)
        self.assertIn("不会", summary["mode"])
        self.assertEqual(summary["configuration"]["execution_backend"], "codex_cli")

    def test_execute_logs_immediately_and_resume_skips_success(self) -> None:
        endpoint = FakeResponses()
        client = SimpleNamespace(responses=endpoint)
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "run.jsonl"
            first = execute_items(
                self.items,
                self.settings,
                "resume-test",
                log_path,
                resume=False,
                retry_failed=False,
                limit=None,
                client=client,
            )
            second = execute_items(
                self.items,
                self.settings,
                "resume-test",
                log_path,
                resume=True,
                retry_failed=False,
                limit=None,
                client=client,
            )
            records = load_run_records(log_path)
        self.assertEqual(first["executed_in_this_process"], 1)
        self.assertEqual(second["skipped_success"], 1)
        self.assertEqual(endpoint.call_count, 1)
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0]["evaluation"]["structure_passed"])
        self.assertTrue(records[0]["evaluation"]["answer_passed"])

    def test_codex_backend_needs_model_but_not_project_api_key(self) -> None:
        settings = load_settings(environ={"MATH_LLM_MODEL": "fake-model"})

        def adapter(current_settings, current_request, schema):
            return CallResult("success", VALID_RESPONSE, 20, 10, 30, 4, "thread", None, None)

        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "codex.jsonl"
            result = execute_items(
                self.items,
                settings,
                "codex-test",
                log_path,
                resume=False,
                retry_failed=False,
                limit=None,
                execution_backend="codex_cli",
                call_adapter=adapter,
            )
            records = load_run_records(log_path)
        self.assertEqual(result["execution_backend"], "codex_cli")
        self.assertEqual(records[0]["execution_backend"], "codex_cli")
        self.assertEqual(records[0]["backend_details"]["codex_reasoning_effort"], "low")
        self.assertEqual(records[0]["schema_mode"], "codex_output_schema")


if __name__ == "__main__":
    unittest.main()

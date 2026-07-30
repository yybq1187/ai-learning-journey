"""检验日志追加、恢复键和费用边界。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_api import CallRequest, CallResult  # noqa: E402
from run_logging import append_run_record, build_run_record, existing_statuses, load_run_records  # noqa: E402
from settings import load_settings  # noqa: E402


class RunLoggingTests(unittest.TestCase):
    def test_record_is_append_only_and_excludes_sensitive_configuration(self) -> None:
        request = CallRequest(
            experiment_id="test-exp",
            task_id="s2-task-001",
            variant="baseline",
            model="fake-model",
            prompt_version="math_answer_v1",
            prompt_fingerprint="0123456789abcdef",
            system_prompt="system",
            user_prompt="user",
            allowed_source_ids=[],
        )
        result = CallResult("success", "{}", 10, 5, 15, 2, "req", None, None)
        settings = load_settings(environ={
            "MATH_LLM_API_KEY": "secret-value",
            "MATH_LLM_BASE_URL": "https://private.example/v1",
            "MATH_LLM_MODEL": "fake-model",
        })
        record = build_run_record(request, result, settings, {}, [])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            append_run_record(path, record)
            append_run_record(path, record | {"run_id": "second"})
            loaded = load_run_records(path)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(existing_statuses(loaded)[("test-exp", "s2-task-001", "baseline")], "success")
        serialized = str(loaded)
        self.assertNotIn("secret-value", serialized)
        self.assertNotIn("private.example", serialized)
        self.assertIn("未配置价格", loaded[0]["cost_note"])


if __name__ == "__main__":
    unittest.main()

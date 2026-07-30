"""检验界面离线启动、敏感字段隐藏与单题调用限制。"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from app_support import build_live_preview, load_public_experiment, run_single_live_call, task_for_display  # noqa: E402
from settings import load_settings  # noqa: E402
from task_data import DEFAULT_DATA_PATH, load_and_validate_tasks  # noqa: E402


class OneResponse:
    def __init__(self) -> None:
        self.count = 0

    def create(self, **kwargs):
        self.count += 1
        task_id = re.search(r'"task_id":\s*"([^"]+)"', kwargs["input"]).group(1)
        payload = {
            "task_id": task_id,
            "final_answer": "x=3",
            "solution_outline": ["两边同除以 2"],
            "knowledge_points": ["方程"],
            "confidence": "medium",
            "needs_review": False,
            "citations": [],
        }
        return SimpleNamespace(
            output_text=json.dumps(payload, ensure_ascii=False),
            usage=SimpleNamespace(input_tokens=20, output_tokens=10, total_tokens=30),
            _request_id="fake-live",
        )


class AppSupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.task = load_and_validate_tasks(DEFAULT_DATA_PATH).records[0]

    def test_missing_public_report_and_env_is_a_valid_offline_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            records, summary = load_public_experiment(
                Path(directory) / "missing.jsonl", Path(directory) / "missing.json"
            )
        self.assertEqual(records, [])
        self.assertIsNone(summary)

    def test_streamlit_app_executes_offline_without_exception(self) -> None:
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15).run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("数学大模型学习原型", app.title[0].value)
        self.assertTrue(any("解释题" in warning.value for warning in app.warning))

    def test_display_and_preview_hide_reference_answer_keywords_and_url(self) -> None:
        settings = load_settings(environ={
            "MATH_LLM_API_KEY": "private-test-value",
            "MATH_LLM_BASE_URL": "https://private.example/v1",
            "MATH_LLM_MODEL": "fake-model",
        })
        display = task_for_display(self.task)
        preview = build_live_preview(self.task, "baseline", settings)
        serialized = str({"display": display, "preview": preview})
        self.assertNotIn("reference_answer", serialized)
        self.assertNotIn("required_keywords", serialized)
        self.assertNotIn("private-test-value", serialized)
        self.assertNotIn("private.example", serialized)
        self.assertIn("codex_cli_available", preview)

    def test_single_live_call_requires_fee_ack_and_executes_once(self) -> None:
        settings = load_settings(environ={
            "MATH_LLM_API_KEY": "test-key",
            "MATH_LLM_MODEL": "fake-model",
        })
        with self.assertRaisesRegex(ValueError, "费用"):
            run_single_live_call(self.task, "baseline", settings, fee_acknowledged=False)
        endpoint = OneResponse()
        result = run_single_live_call(
            self.task,
            "baseline",
            settings,
            fee_acknowledged=True,
            client=SimpleNamespace(responses=endpoint),
        )
        self.assertEqual(endpoint.count, 1)
        self.assertEqual(result["execution"]["executed_in_this_process"], 1)
        self.assertNotIn("reference_answer", str(result))


if __name__ == "__main__":
    unittest.main()

"""阶段五应用离线状态、敏感字段隐藏和单次调用边界测试。"""

from __future__ import annotations

import json
import runpy
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_api import CallResult  # noqa: E402
from settings import LLMSettings  # noqa: E402
from stage5_app_support import (  # noqa: E402
    build_stage5_live_preview,
    load_stage5_public,
    run_single_stage5_live_call,
)


def settings() -> LLMSettings:
    return LLMSettings(
        "private-secret", "https://private.example/v1", "gpt-5.6-terra", "test",
        "responses", "prompt", 60, None, None,
    )


class StageFiveAppTests(unittest.TestCase):
    def test_missing_reports_and_env_are_valid_offline_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public = load_stage5_public(root / "missing.jsonl", root / "missing.json")
        self.assertEqual([], public["records"])
        self.assertIsNone(public["summary"])

    def test_preview_hides_private_evaluation_data_credentials_and_tool_result(self) -> None:
        preview = build_stage5_live_preview(
            "s5-eval-algebra-01", "retrieval_tool_v3", settings()
        )
        serialized = json.dumps(preview, ensure_ascii=False)
        for forbidden in (
            "reference_value", "reference_normalized", "concept_groups", "expected_source_ids",
            "expected_evidence_unit_ids", "private-secret", "private.example",
            "result_value",
        ):
            self.assertNotIn(forbidden, serialized)
        self.assertEqual(1, preview["call_count"])
        self.assertIn("探索性", preview["experiment_boundary"])

    def test_single_live_call_requires_confirmation_and_calls_adapter_once(self) -> None:
        calls = 0

        def adapter(llm_settings, request, schema, item):
            nonlocal calls
            calls += 1
            context = item.contexts[0]
            payload = {
                "task_id": request.task_id,
                "answer_type": item.task["answer_type"],
                "answer_value": "3",
                "short_answer": "x=3",
                "explanation": "把常数项移到另一边并除以系数。",
                "knowledge_points": ["一元一次方程"],
                "confidence": "high",
                "needs_review": False,
                "citations": [{
                    "source_id": context["source_id"],
                    "evidence_unit_id": context["evidence_units"][0]["evidence_unit_id"],
                    "supports": "explanation",
                }],
                "tool_evidence_ids": item.allowed_tool_evidence_ids,
            }
            return CallResult(
                "success", json.dumps(payload, ensure_ascii=False), 1, 1, 2, 1,
                "private-request-id", None, None,
            )

        with self.assertRaises(ValueError):
            run_single_stage5_live_call(
                "s5-eval-algebra-01", "retrieval_tool_v3", settings(),
                call_acknowledged=False, adapter=adapter,
            )
        self.assertEqual(0, calls)
        with tempfile.TemporaryDirectory() as directory, patch(
            "stage5_app_support.experiment_log_path",
            return_value=Path(directory) / "run.jsonl",
        ):
            result = run_single_stage5_live_call(
                "s5-eval-algebra-01", "retrieval_tool_v3", settings(),
                call_acknowledged=True, adapter=adapter,
                now=datetime(2026, 1, 1, tzinfo=timezone.utc),
            )
        self.assertEqual(1, calls)
        self.assertEqual(1, result["call_count"])
        serialized = json.dumps(result, ensure_ascii=False)
        for forbidden in (
            "private-request-id", "private-secret", "private.example",
            "reference_value", "concept_groups", "expected_source_ids",
        ):
            self.assertNotIn(forbidden, serialized)

    def test_streamlit_v3_executes_in_bare_offline_mode(self) -> None:
        with patch("streamlit.button", return_value=False):
            runpy.run_path(str(PROJECT_ROOT / "app_stage5.py"), run_name="stage5_app_test")


if __name__ == "__main__":
    unittest.main()

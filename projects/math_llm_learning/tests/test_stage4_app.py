"""测试阶段四应用离线启动、信息隐藏和单题调用次数。"""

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
from stage4_app_support import (  # noqa: E402
    build_stage4_live_preview,
    load_stage4_public,
    run_single_stage4_live_call,
)


def settings() -> LLMSettings:
    return LLMSettings("secret", "https://private.example/v1", "gpt-5.6-terra", "test", "responses", "prompt", 60, None, None)


class StageFourAppTests(unittest.TestCase):
    def test_missing_reports_and_env_are_valid_offline_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public = load_stage4_public(root / "missing.jsonl", root / "missing.json")
        self.assertEqual(public["records"], [])
        self.assertIsNone(public["summary"])

    def test_preview_hides_reference_expected_sources_and_credentials(self) -> None:
        preview = build_stage4_live_preview("s3-algebra-10", "retrieval_tool_v2", settings())
        serialized = json.dumps(preview, ensure_ascii=False)
        self.assertNotIn("reference_answer", serialized)
        self.assertNotIn("expected_source_ids", serialized)
        self.assertNotIn("secret", serialized)
        self.assertNotIn("private.example", serialized)
        self.assertNotIn("result_value", serialized)
        self.assertEqual(preview["call_count"], 1)

    def test_single_live_call_requires_ack_and_calls_adapter_once(self) -> None:
        calls = 0

        def adapter(llm_settings, request, schema, item):
            nonlocal calls
            calls += 1
            payload = {
                "task_id": request.task_id,
                "short_answer": "x=2",
                "explanation": "两边做等价变形。",
                "knowledge_points": ["一元一次方程"],
                "confidence": "high",
                "needs_review": False,
                "citations": request.allowed_source_ids[:1],
                "tool_evidence_ids": item.allowed_tool_evidence_ids,
            }
            return CallResult("success", json.dumps(payload, ensure_ascii=False), 1, 1, 2, 1, "private-request", None, None)

        with self.assertRaises(ValueError):
            run_single_stage4_live_call(
                "s3-algebra-10", "retrieval_tool_v2", settings(),
                call_acknowledged=False, adapter=adapter,
            )
        self.assertEqual(calls, 0)
        with tempfile.TemporaryDirectory() as directory, patch(
            "stage4_app_support.experiment_log_path",
            return_value=Path(directory) / "run.jsonl",
        ):
            result = run_single_stage4_live_call(
                "s3-algebra-10", "retrieval_tool_v2", settings(),
                call_acknowledged=True, adapter=adapter,
                now=datetime(2026, 1, 1, tzinfo=timezone.utc),
            )
        self.assertEqual(calls, 1)
        self.assertEqual(result["call_count"], 1)
        serialized = json.dumps(result, ensure_ascii=False)
        self.assertNotIn("private-request", serialized)
        self.assertNotIn("secret", serialized)
        self.assertNotIn("reference_answer", serialized)
        self.assertNotIn("reference_expression", serialized)
        self.assertNotIn("required_keywords", serialized)
        self.assertNotIn("concept_groups", serialized)

    def test_streamlit_v2_executes_in_bare_offline_mode(self) -> None:
        with patch("streamlit.button", return_value=False):
            runpy.run_path(str(PROJECT_ROOT / "app_stage4.py"), run_name="stage4_app_test")


if __name__ == "__main__":
    unittest.main()

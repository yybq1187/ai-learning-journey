"""阶段六探索性单题调用的显式确认、单次调用和脱敏测试。"""

from __future__ import annotations

import json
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
from stage6_codex_telemetry import CodexExecutionTelemetry, Stage6CodexOutcome  # noqa: E402
from stage6_live_support import build_stage6_live_preview, run_single_stage6_live_call  # noqa: E402


def settings() -> LLMSettings:
    return LLMSettings(
        "private-secret", "https://private.example/v1", "gpt-5.6-terra", "test",
        "responses", "prompt", 60, None, None,
    )


class StageSixLiveSupportTests(unittest.TestCase):
    def test_preview_hides_reference_credentials_and_tool_result(self) -> None:
        preview = build_stage6_live_preview(
            "s6-prot-algebra-01", "retrieval_tool_v4", settings()
        )
        serialized = json.dumps(preview, ensure_ascii=False)
        for forbidden in (
            "reference_value", "concept_grammar", "tool_contract", "expected_source",
            "private-secret", "private.example", "result_value", "result_text",
        ):
            self.assertNotIn(forbidden, serialized)
        self.assertEqual(1, preview["call_count"])

    def test_single_call_requires_confirmation_and_calls_caller_once(self) -> None:
        calls = 0

        def caller(llm_settings, request, schema, metadata):
            nonlocal calls
            calls += 1
            source_id = request.allowed_source_ids[0]
            unit_id = metadata["provided_units_by_source"][source_id][0]
            payload = {
                "task_id": request.task_id,
                "answer_type": "equation_solution",
                "answer_value": "x=3",
                "short_answer": "x=3",
                "explanation": "移项后除以系数。",
                "knowledge_points": ["一元一次方程"],
                "confidence": "high",
                "needs_review": False,
                "citations": [{"source_id": source_id, "evidence_unit_id": unit_id, "supports": "explanation"}],
                "tool_evidence_ids": metadata["allowed_tool_evidence_ids"],
            }
            result = CallResult(
                "success", json.dumps(payload, ensure_ascii=False), 1, 1, 2, 1,
                "private-request-id", None, None,
            )
            telemetry = CodexExecutionTelemetry(
                True, 1, 1, 1, 4, 10, 0, 1, None, "success", True,
            )
            return Stage6CodexOutcome(result, telemetry)

        with self.assertRaises(ValueError):
            run_single_stage6_live_call(
                "s6-prot-algebra-01", "retrieval_tool_v4", settings(),
                call_acknowledged=False, caller=caller,
            )
        self.assertEqual(0, calls)
        with tempfile.TemporaryDirectory() as directory, patch(
            "stage6_live_support.experiment_log_path",
            return_value=Path(directory) / "run.jsonl",
        ):
            result = run_single_stage6_live_call(
                "s6-prot-algebra-01", "retrieval_tool_v4", settings(),
                call_acknowledged=True, caller=caller,
                now=datetime(2026, 1, 1, tzinfo=timezone.utc),
            )
        self.assertEqual(1, calls)
        serialized = json.dumps(result, ensure_ascii=False)
        for forbidden in (
            "private-request-id", "private-secret", "private.example",
            "reference_value", "tool_contract", "expected_source_ids",
        ):
            self.assertNotIn(forbidden, serialized)
        self.assertTrue(result["local_log_saved"])


if __name__ == "__main__":
    unittest.main()

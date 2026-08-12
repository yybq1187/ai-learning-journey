"""测试阶段四 35 项矩阵、冻结、dry-run、恢复和假客户端全流程。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_api import CallResult  # noqa: E402
from settings import LLMSettings  # noqa: E402
from stage4_experiment import (  # noqa: E402
    build_freeze_manifest,
    build_public_reports,
    dry_run,
    execute,
    load_prepared_items,
)


def settings() -> LLMSettings:
    return LLMSettings(None, None, "gpt-5.6-terra", "test", "responses", "prompt", 60, None, None)


def fake_adapter(llm_settings, request, schema, item):
    # 假客户端只验证流程和引用/工具字段，不冒充真实模型表现。
    payload = {
        "task_id": request.task_id,
        "short_answer": item.task["verification"]["reference_answer"],
        "explanation": item.task["verification"]["reference_answer"],
        "knowledge_points": ["离线集成测试"],
        "confidence": "low",
        "needs_review": item.task["task_type"] == "explanation",
        "citations": request.allowed_source_ids[:1],
        "tool_evidence_ids": item.allowed_tool_evidence_ids,
    }
    return CallResult(
        "success", json.dumps(payload, ensure_ascii=False), 100, 20, 120, 5,
        "fake-request", None, None,
    )


class StageFourExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks, cls.items, cls.known_source_ids = load_prepared_items()

    def _manifest(self, directory: str, experiment_id: str) -> Path:
        path = Path(directory) / "freeze.json"
        manifest = build_freeze_manifest(
            self.items, settings(), experiment_id, "test-implementation-commit"
        )
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def test_matrix_is_exactly_thirty_five(self) -> None:
        self.assertEqual(len(self.tasks), 15)
        self.assertEqual(len(self.items), 35)
        self.assertEqual(sum(item.variant == "retrieval_tool_v2" for item in self.items), 5)
        self.assertTrue(all(
            item.tool_evidence and item.tool_evidence["status"] == "success"
            for item in self.items if item.variant == "retrieval_tool_v2"
        ))

    def test_dry_run_never_initializes_cli_or_network(self) -> None:
        with patch("stage4_experiment.validate_frozen_manifest", return_value={"manifest_fingerprint": "test"}), patch(
            "stage4_experiment.discover_codex_executable", return_value="codex"
        ), patch("subprocess.Popen", side_effect=AssertionError("dry-run started process")), patch(
            "socket.socket", side_effect=AssertionError("dry-run opened socket")
        ):
            result = dry_run(self.items, settings(), "stage4-test")
        self.assertEqual(result["planned_call_count"], 35)
        self.assertEqual(result["variant_counts"], {
            "baseline_v2": 15, "retrieval_tool_v2": 5, "retrieval_v2": 15,
        })

    def test_fake_client_completes_35_and_resume_calls_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "stage4_experiment.validate_frozen_manifest", return_value={}
        ):
            log_path = Path(directory) / "run.jsonl"
            first = execute(
                self.items, settings(), "stage4-test", log_path, self.known_source_ids,
                resume=False, limit=None, adapter=fake_adapter,
            )
            second = execute(
                self.items, settings(), "stage4-test", log_path, self.known_source_ids,
                resume=True, limit=None, adapter=fake_adapter,
            )
            records, summary = build_public_reports(
                self.tasks, self.items, "stage4-test", log_path
            )
        self.assertEqual(first["executed_in_this_process"], 35)
        self.assertEqual(second["executed_in_this_process"], 0)
        self.assertEqual(len(records), 35)
        self.assertTrue(summary["complete_initial_matrix"])

    def test_recorded_api_error_is_not_retried_by_resume(self) -> None:
        calls = 0

        def error_adapter(llm_settings, request, schema, item):
            nonlocal calls
            calls += 1
            return CallResult("api_error", None, None, None, None, 1, None, "Temporary", "temporary")

        with tempfile.TemporaryDirectory() as directory, patch(
            "stage4_experiment.validate_frozen_manifest", return_value={}
        ):
            log_path = Path(directory) / "run.jsonl"
            first = execute(
                self.items[:1], settings(), "stage4-error", log_path, self.known_source_ids,
                resume=False, limit=None, adapter=error_adapter,
            )
            second = execute(
                self.items[:1], settings(), "stage4-error", log_path, self.known_source_ids,
                resume=True, limit=None, adapter=error_adapter,
            )
        self.assertEqual(calls, 1)
        self.assertEqual(first["recorded_initial_items"], 1)
        self.assertEqual(second["executed_in_this_process"], 0)

    def test_public_report_excludes_raw_response_and_request_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "stage4_experiment.validate_frozen_manifest", return_value={}
        ):
            log_path = Path(directory) / "run.jsonl"
            execute(
                self.items, settings(), "stage4-public", log_path, self.known_source_ids,
                resume=False, limit=None, adapter=fake_adapter,
            )
            records, _ = build_public_reports(
                self.tasks, self.items, "stage4-public", log_path
            )
        serialized = json.dumps(records, ensure_ascii=False)
        self.assertNotIn("raw_response", serialized)
        self.assertNotIn("request_id", serialized)
        self.assertNotIn("fake-request", serialized)


if __name__ == "__main__":
    unittest.main()

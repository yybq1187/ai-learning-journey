"""阶段五冻结、dry-run、50 项假客户端与公开脱敏测试。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from llm_api import CallResult
from settings import LLMSettings
from stage5_experiment import (
    build_freeze_manifest, build_public_reports, dry_run, execute, load_prepared_items,
)


def settings() -> LLMSettings:
    return LLMSettings(None, None, "gpt-5.6-terra", "test", "responses", "prompt", 60, None, None)


def fake_adapter(llm_settings, request, schema, item):
    citations = []
    if item.variant != "baseline_v3":
        first_context = item.contexts[0]
        citations = [{
            "source_id": first_context["source_id"],
            "evidence_unit_id": first_context["evidence_units"][0]["evidence_unit_id"],
            "supports": "short_answer",
        }]
    payload = {
        "task_id": request.task_id,
        "answer_type": item.task["answer_type"],
        "answer_value": item.task["reference_value"],
        "short_answer": item.task["reference_value"],
        "explanation": item.task["reference_value"],
        "knowledge_points": ["离线集成测试"],
        "confidence": "low",
        "needs_review": item.task["task_type"] == "explanation",
        "citations": citations,
        "tool_evidence_ids": item.allowed_tool_evidence_ids,
    }
    return CallResult(
        "success", json.dumps(payload, ensure_ascii=False), 100, 20, 120, 5,
        "fake-request-id", None, None,
    )


class StageFiveExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks, cls.items, cls.all_units = load_prepared_items()

    def test_manifest_and_dry_run_have_exact_fifty_item_contract(self) -> None:
        manifest = build_freeze_manifest(
            self.items, settings(), "stage5-test", "test-implementation-commit"
        )
        self.assertEqual(20, manifest["task_count"])
        self.assertEqual(50, manifest["planned_call_count"])
        self.assertEqual(80, manifest["evidence_unit_count"])
        self.assertEqual(5, manifest["robustness_pair_count"])
        self.assertEqual({
            "baseline_v3": 20, "retrieval_tool_v3": 10, "retrieval_v3": 20,
        }, manifest["variant_counts"])
        with patch("stage5_experiment.validate_frozen_manifest", return_value={"manifest_fingerprint": "test"}), patch(
            "stage5_experiment.discover_codex_executable", return_value="codex"
        ), patch("subprocess.Popen", side_effect=AssertionError("dry-run 启动了进程")), patch(
            "socket.socket", side_effect=AssertionError("dry-run 打开了网络")
        ):
            result = dry_run(self.items, settings(), "stage5-test")
        self.assertEqual("dry-run，未初始化模型调用", result["mode"])
        self.assertEqual(50, result["planned_call_count"])

    def test_fake_client_completes_fifty_and_resume_calls_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "stage5_experiment.validate_frozen_manifest", return_value={}
        ):
            log_path = Path(directory) / "run.jsonl"
            first = execute(
                self.items, settings(), "stage5-fake", log_path, self.all_units,
                resume=False, limit=None, adapter=fake_adapter,
            )
            second = execute(
                self.items, settings(), "stage5-fake", log_path, self.all_units,
                resume=True, limit=None, adapter=fake_adapter,
            )
            records, summary = build_public_reports(
                self.tasks, self.items, "stage5-fake", log_path
            )
        self.assertEqual(50, first["model_calls_in_this_process"])
        self.assertEqual(0, second["model_calls_in_this_process"])
        self.assertEqual(50, len(records))
        self.assertTrue(summary["complete_initial_matrix"])
        self.assertEqual(5, len(summary["robustness_pairs"]))

    def test_structure_failure_and_api_error_are_terminal_on_resume(self) -> None:
        calls = 0

        def malformed_adapter(llm_settings, request, schema, item):
            nonlocal calls
            calls += 1
            return CallResult("success", "{}", 1, 1, 2, 1, "private-id", None, None)

        with tempfile.TemporaryDirectory() as directory, patch(
            "stage5_experiment.validate_frozen_manifest", return_value={}
        ):
            path = Path(directory) / "run.jsonl"
            execute(self.items[:1], settings(), "stage5-terminal", path, self.all_units,
                    resume=False, limit=None, adapter=malformed_adapter)
            execute(self.items[:1], settings(), "stage5-terminal", path, self.all_units,
                    resume=True, limit=None, adapter=malformed_adapter)
        self.assertEqual(1, calls)

    def test_public_records_exclude_private_fields_and_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "stage5_experiment.validate_frozen_manifest", return_value={}
        ):
            path = Path(directory) / "run.jsonl"
            execute(self.items, settings(), "stage5-public", path, self.all_units,
                    resume=False, limit=None, adapter=fake_adapter)
            records, summary = build_public_reports(self.tasks, self.items, "stage5-public", path)
        serialized = json.dumps(records, ensure_ascii=False)
        for forbidden in (
            "raw_response", "request_id", "fake-request-id", "reference_value",
            "expected_source_ids", "expected_evidence_unit_ids",
            "C:\\Users\\", "E:\\work\\", "Authorization", "Bearer ",
        ):
            self.assertNotIn(forbidden, serialized)
        self.assertFalse(any(
            key == "concept_groups"
            for record in records
            for key in record
        ))
        self.assertFalse(summary["public_sanitization"]["raw_response_included"])


if __name__ == "__main__":
    unittest.main()

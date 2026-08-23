"""阶段六 50 项矩阵、冻结、dry-run 和可恢复 fake-client 测试。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter
from decimal import Decimal
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from llm_api import CallResult  # noqa: E402
from settings import LLMSettings  # noqa: E402
from stage6_codex_telemetry import CodexExecutionTelemetry, Stage6CodexOutcome  # noqa: E402
from stage6_experiment import (  # noqa: E402
    EXPERIMENT_ID, build_stage6_manifest, dry_run_stage6, execute_stage6,
    load_prepared_stage6_items, validate_stage6_manifest, write_stage6_manifest,
)
from stage6_workflow import StateTraceV4, build_stage6_plan  # noqa: E402


def fake_settings() -> LLMSettings:
    return LLMSettings(None, None, "gpt-5.6-terra", "codex", "responses", "native", 60, None, None)


class FakeCaller:
    def __init__(self, prepared_by_key: dict[tuple[str, str], object]) -> None:
        self.prepared_by_key = prepared_by_key
        self.calls: list[tuple[str, str]] = []

    def __call__(self, _settings, request, _schema, metadata):
        key = (request.task_id, request.variant)
        self.calls.append(key)
        prepared = self.prepared_by_key[key]
        task = prepared.task
        citations = []
        if request.variant != "baseline_v4":
            source = next(iter(metadata["provided_units_by_source"]))
            unit = metadata["provided_units_by_source"][source][0]
            citations = [{"source_id": source, "evidence_unit_id": unit, "supports": "answer_value"}]
        payload = {
            "task_id": task["task_id"], "answer_type": task["answer_type"],
            "answer_value": task["reference_value"], "short_answer": task["reference_value"],
            "explanation": task["reference_value"], "knowledge_points": ["fake-client"],
            "confidence": "medium", "needs_review": False, "citations": citations,
            "tool_evidence_ids": metadata["allowed_tool_evidence_ids"],
        }
        raw = json.dumps(payload, ensure_ascii=False)
        telemetry = CodexExecutionTelemetry(True, 1, 2, 3, 2, 10, 0, 5, None, "success", True)
        return Stage6CodexOutcome(CallResult("success", raw, 10, 5, 15, 5, None, None, None), telemetry)


class StageSixExperimentTests(unittest.TestCase):
    def test_matrix_is_exactly_20_20_10_in_stable_order(self) -> None:
        plan = build_stage6_plan()
        self.assertEqual(50, len(plan))
        self.assertEqual(Counter({"baseline_v4": 20, "retrieval_v4": 20, "retrieval_tool_v4": 10}), Counter(item.variant for item in plan))
        self.assertEqual(list(range(1, 51)), [item.position for item in plan])
        self.assertEqual(("baseline_v4", "retrieval_v4", "retrieval_tool_v4"), tuple(item.variant for item in plan[:3]))

    def test_dry_run_never_initializes_a_client(self) -> None:
        report = dry_run_stage6(codex_available=True, manifest_path=Path("missing-stage6-manifest.json"))
        self.assertEqual(50, report["planned_call_count"])
        self.assertFalse(report["model_calls_initialized"])
        self.assertIn("未初始化模型调用", report["mode"])

    def test_fake_client_completes_fifty_and_resume_calls_zero(self) -> None:
        prepared = load_prepared_stage6_items()
        fake = FakeCaller({(item.plan.task_id, item.plan.variant): item for item in prepared})
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "runs.jsonl"
            # execute_stage6 固定验证默认 manifest；测试期间临时写入再恢复不会修改仓库文件。
            original = (PROJECT_ROOT / "data" / "stage6_freeze_manifest.json").read_bytes() if (PROJECT_ROOT / "data" / "stage6_freeze_manifest.json").exists() else None
            manifest = build_stage6_manifest(implementation_commit="test-commit")
            write_stage6_manifest(manifest)
            try:
                rows = execute_stage6(fake_settings(), log_path=log_path, caller=fake)
                self.assertEqual(50, len(rows))
                self.assertEqual(50, len(fake.calls))
                execute_stage6(fake_settings(), log_path=log_path, caller=fake)
                self.assertEqual(50, len(fake.calls))
            finally:
                target = PROJECT_ROOT / "data" / "stage6_freeze_manifest.json"
                if original is None:
                    target.unlink(missing_ok=True)
                else:
                    target.write_bytes(original)

    def test_state_machine_rejects_skip_and_terminal_continuation(self) -> None:
        trace = StateTraceV4()
        with self.assertRaises(ValueError):
            trace.transition("request_sent")
        trace.transition("context_ready")
        trace.transition("request_sent")
        trace.transition("api_error")
        with self.assertRaises(ValueError):
            trace.transition("logged")


if __name__ == "__main__":
    unittest.main()

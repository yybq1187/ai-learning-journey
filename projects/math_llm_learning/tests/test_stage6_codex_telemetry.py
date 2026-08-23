"""阶段六 CLI 分层遥测与公开脱敏测试。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from llm_api import CallRequest  # noqa: E402
from settings import LLMSettings  # noqa: E402
from stage6_codex_telemetry import (  # noqa: E402
    CodexExecutionTelemetry,
    MonitoredProcessResult,
    TelemetryTimeoutPolicy,
    call_codex_cli_stage6,
    public_telemetry,
)


def settings() -> LLMSettings:
    return LLMSettings(
        api_key=None, base_url=None, model="gpt-5.6-terra", provider_label="codex",
        api_mode="responses", schema_mode="native", timeout_seconds=60,
        input_price_per_million=None, output_price_per_million=None,
    )


def request() -> CallRequest:
    return CallRequest(
        experiment_id="stage6-test", task_id="task-1", variant="baseline_v4",
        model="gpt-5.6-terra", prompt_version="v4", prompt_fingerprint="abc",
        system_prompt="system", user_prompt="user", allowed_source_ids=[],
    )


def executor_result(*, timeout: str | None = None, returncode: int = 0, final: str = "{}") -> MonitoredProcessResult:
    stdout = "\n".join([
        json.dumps({"type": "thread.started", "thread_id": "local-thread"}),
        json.dumps({"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}),
    ])
    telemetry = CodexExecutionTelemetry(
        True, 5, 20, 40, 2, len(stdout.encode()), 0, 50,
        timeout, "timeout" if timeout else ("success" if returncode == 0 else "nonzero_exit"), True,
    )
    return MonitoredProcessResult(stdout, "", returncode, final, telemetry)


class StageSixCodexTelemetryTests(unittest.TestCase):
    def _call(self, monitored: MonitoredProcessResult):
        def fake_executor(*_args, **_kwargs):
            return monitored
        return call_codex_cli_stage6(
            settings(), request(), {"type": "object"}, executable="codex-test",
            executor=fake_executor, timeout_policy=TelemetryTimeoutPolicy(1, 1, 1, 1),
        )

    def test_success_maps_usage_and_public_telemetry(self) -> None:
        outcome = self._call(executor_result())
        self.assertEqual("success", outcome.result.status)
        self.assertEqual(15, outcome.result.total_tokens)
        public = public_telemetry(outcome.telemetry)
        self.assertTrue(public["first_event_observed"])
        self.assertNotIn("stdout_bytes", public)
        self.assertNotIn("local-thread", json.dumps(public))

    def test_each_timeout_layer_is_terminal_and_explicit(self) -> None:
        for layer in (
            "process_launch_timeout", "first_event_timeout", "idle_output_timeout",
            "total_execution_timeout", "unknown_timeout",
        ):
            outcome = self._call(executor_result(timeout=layer))
            self.assertEqual("api_error", outcome.result.status)
            self.assertEqual("CodexCliTimeout", outcome.result.error_type)
            self.assertEqual(layer, outcome.telemetry.timeout_layer)

    def test_nonzero_exit_and_empty_response_are_separate(self) -> None:
        failed = self._call(executor_result(returncode=2, final=""))
        self.assertEqual("CodexCliError", failed.result.error_type)
        empty = self._call(executor_result(final=""))
        self.assertEqual("empty_response", empty.result.status)

    def test_public_telemetry_excludes_sensitive_fields(self) -> None:
        public = public_telemetry(executor_result().telemetry)
        serialized = json.dumps(public)
        for name in ("command", "stdout", "stderr", "request_id", "thread_id", "workdir"):
            self.assertNotIn(name, serialized)


if __name__ == "__main__":
    unittest.main()

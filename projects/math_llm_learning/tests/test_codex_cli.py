"""检验 Codex CLI 适配器的隔离、结构化输出和错误边界。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from codex_cli import call_codex_cli  # noqa: E402
from llm_api import CallRequest  # noqa: E402
from settings import load_settings  # noqa: E402


SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["task_id"],
    "properties": {"task_id": {"type": "string"}},
}


def request() -> CallRequest:
    return CallRequest(
        experiment_id="codex-test",
        task_id="s2-task-001",
        variant="baseline",
        model="fake-model",
        prompt_version="math_answer_v1",
        prompt_fingerprint="0123456789abcdef",
        system_prompt="system",
        user_prompt="user",
        allowed_source_ids=[],
    )


class SuccessfulRunner:
    def __init__(self) -> None:
        self.command: list[str] = []
        self.kwargs = {}

    def __call__(self, command, **kwargs):
        self.command = command
        self.kwargs = kwargs
        output_path = Path(command[command.index("--output-last-message") + 1])
        output_path.write_text('{"task_id":"s2-task-001"}', encoding="utf-8")
        stdout = "\n".join([
            json.dumps({"type": "thread.started", "thread_id": "thread-test"}),
            json.dumps({
                "type": "turn.completed",
                "usage": {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
            }),
        ])
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")


class CodexCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_settings(environ={
            "MATH_LLM_API_KEY": "secret-value",
            "MATH_LLM_BASE_URL": "https://private.example/v1",
            "MATH_LLM_MODEL": "fake-model",
        })

    def test_success_uses_isolated_cli_without_passing_project_secrets(self) -> None:
        runner = SuccessfulRunner()
        result = call_codex_cli(
            self.settings,
            request(),
            SCHEMA,
            executable="codex-test",
            runner=runner,
        )
        self.assertEqual(result.status, "success")
        self.assertEqual(result.request_id, "thread-test")
        self.assertEqual(result.total_tokens, 15)
        self.assertIn("read-only", runner.command)
        self.assertIn("shell_environment_policy.inherit=none", runner.command)
        self.assertIn('model_reasoning_effort="low"', runner.command)
        self.assertIn("--ephemeral", runner.command)
        self.assertTrue(any("request_max_retries=0" in item for item in runner.command))
        self.assertTrue(any("stream_max_retries=0" in item for item in runner.command))
        self.assertNotIn("secret-value", str(runner.command))
        self.assertNotIn("private.example", str(runner.command))
        self.assertFalse(any(name.startswith("MATH_LLM_") for name in runner.kwargs["env"]))

    def test_tool_use_is_rejected_as_an_experiment_error(self) -> None:
        def tool_runner(command, **kwargs):
            output_path = Path(command[command.index("--output-last-message") + 1])
            output_path.write_text('{"task_id":"s2-task-001"}', encoding="utf-8")
            stdout = json.dumps({
                "type": "item.completed",
                "item": {"type": "command_execution", "command": "pwd"},
            })
            return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

        result = call_codex_cli(
            self.settings,
            request(),
            SCHEMA,
            executable="codex-test",
            runner=tool_runner,
        )
        self.assertEqual(result.status, "api_error")
        self.assertEqual(result.error_type, "CodexToolUseDetected")

    def test_cli_error_is_sanitized(self) -> None:
        def failed_runner(command, **kwargs):
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="secret-value failed at https://private.example/v1",
            )

        result = call_codex_cli(
            self.settings,
            request(),
            SCHEMA,
            executable="codex-test",
            runner=failed_runner,
        )
        self.assertEqual(result.status, "api_error")
        self.assertNotIn("secret-value", result.sanitized_error or "")
        self.assertNotIn("private.example", result.sanitized_error or "")

    def test_cli_error_keeps_tail_after_nonfatal_startup_warnings(self) -> None:
        def failed_runner(command, **kwargs):
            warnings = "WARN remote plugin catalog authentication required\n" * 80
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr=warnings + "ERROR output schema contains unsupported keyword uniqueItems",
            )

        result = call_codex_cli(
            self.settings,
            request(),
            SCHEMA,
            executable="codex-test",
            runner=failed_runner,
        )
        self.assertEqual(result.status, "api_error")
        self.assertIn("unsupported keyword", result.sanitized_error or "")


if __name__ == "__main__":
    unittest.main()

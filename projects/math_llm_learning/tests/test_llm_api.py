"""用假客户端检验两类兼容接口，不发起网络请求。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_api import CallRequest, call_llm, sanitize_error  # noqa: E402
from settings import load_settings  # noqa: E402


SCHEMA = {"type": "object", "additionalProperties": False, "properties": {}}


def request() -> CallRequest:
    return CallRequest(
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


class CapturingCreate:
    def __init__(self, response=None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


class LLMApiTests(unittest.TestCase):
    def test_responses_prompt_mode_maps_text_and_usage(self) -> None:
        endpoint = CapturingCreate(SimpleNamespace(
            output_text='{"ok": true}',
            usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
            _request_id="req-1",
        ))
        client = SimpleNamespace(responses=endpoint)
        settings = load_settings(environ={
            "MATH_LLM_API_KEY": "test-key",
            "MATH_LLM_MODEL": "fake-model",
        })
        result = call_llm(client, settings, request(), SCHEMA)
        self.assertEqual(result.status, "success")
        self.assertEqual((result.input_tokens, result.output_tokens, result.total_tokens), (10, 5, 15))
        self.assertNotIn("text", endpoint.kwargs)

    def test_chat_native_mode_uses_json_schema_without_fallback(self) -> None:
        endpoint = CapturingCreate(SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
            usage=SimpleNamespace(prompt_tokens=8, completion_tokens=4, total_tokens=12),
            _request_id="req-2",
        ))
        client = SimpleNamespace(chat=SimpleNamespace(completions=endpoint))
        settings = load_settings(environ={
            "MATH_LLM_API_KEY": "test-key",
            "MATH_LLM_MODEL": "fake-model",
            "MATH_LLM_API_MODE": "chat_completions",
            "MATH_LLM_SCHEMA_MODE": "native",
        })
        result = call_llm(client, settings, request(), SCHEMA)
        self.assertEqual(result.status, "success")
        self.assertEqual(endpoint.kwargs["response_format"]["type"], "json_schema")
        self.assertEqual(result.total_tokens, 12)

    def test_empty_response_and_api_error_are_explicit(self) -> None:
        empty_endpoint = CapturingCreate(SimpleNamespace(output_text=" ", usage=None))
        settings = load_settings(environ={
            "MATH_LLM_API_KEY": "test-key",
            "MATH_LLM_BASE_URL": "https://secret.example/v1",
            "MATH_LLM_MODEL": "fake-model",
        })
        empty_result = call_llm(SimpleNamespace(responses=empty_endpoint), settings, request(), SCHEMA)
        self.assertEqual(empty_result.status, "empty_response")

        bearer_text = "Bear" + "er secret-token"
        error_endpoint = CapturingCreate(error=RuntimeError(
            bearer_text + " at https://secret.example/v1?api_key=secret"
        ))
        error_result = call_llm(SimpleNamespace(responses=error_endpoint), settings, request(), SCHEMA)
        self.assertEqual(error_result.status, "api_error")
        self.assertNotIn("secret-token", error_result.sanitized_error)
        self.assertNotIn("secret.example", error_result.sanitized_error)

    def test_error_sanitizer_removes_key_and_url(self) -> None:
        fake_key = "s" + "k-abcdefgh123456"
        cleaned = sanitize_error(f"failed for {fake_key} at https://x.test/v1?a=1")
        self.assertNotIn("sk-", cleaned)
        self.assertNotIn("x.test", cleaned)


if __name__ == "__main__":
    unittest.main()

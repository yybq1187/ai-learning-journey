"""把 Responses 与 Chat Completions 统一转换为同一种调用结果。

这一层没有隐式接口降级：配置为 ``responses`` 时只调用 Responses API，配置为
``chat_completions`` 时只调用 Chat Completions。这样一次实验不会在不知情的情况
下改变接口、计费或输出行为。OpenAI SDK 自带的网络重试也被显式关闭。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Literal

from openai import OpenAI

from settings import LLMSettings, require_execution_settings


CallStatus = Literal["success", "api_error", "empty_response"]
Variant = Literal[
    "baseline", "retrieval",
    "baseline_v2", "retrieval_v2", "retrieval_tool_v2",
]


@dataclass(frozen=True)
class CallRequest:
    """保存一次与厂商接口无关的模型调用输入。"""

    experiment_id: str
    task_id: str
    variant: Variant
    model: str
    prompt_version: str
    prompt_fingerprint: str
    system_prompt: str
    user_prompt: str
    allowed_source_ids: list[str]


@dataclass(frozen=True)
class CallResult:
    """保存后续解析、评测和报告共同使用的调用结果。"""

    status: CallStatus
    raw_response: str | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    latency_ms: int
    request_id: str | None
    error_type: str | None
    sanitized_error: str | None


URL_PATTERN = re.compile(r"https?://[^\s\]\[(){}<>\"']+", re.IGNORECASE)
BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+\-/=]+")
KEY_PATTERN = re.compile(r"\b(?:sk|sess)-[A-Za-z0-9_-]{8,}\b")


def sanitize_error(error: BaseException | str, sensitive_values: tuple[str, ...] = ()) -> str:
    """清理错误中的密钥、Bearer token 和 URL，避免日志泄露连接信息。"""
    message = str(error)
    for value in sensitive_values:
        if value:
            message = message.replace(value, "[REDACTED]")
    message = BEARER_PATTERN.sub("Bearer [REDACTED]", message)
    message = KEY_PATTERN.sub("[REDACTED_KEY]", message)
    message = URL_PATTERN.sub("[REDACTED_URL]", message)
    # 第三方服务有时会返回整段 HTML；保留前 1000 字符足够定位错误类型。
    return message[:1000]


def create_openai_client(settings: LLMSettings) -> OpenAI:
    """建立官方 SDK 客户端，并关闭默认重试以控制真实请求次数。"""
    require_execution_settings(settings)
    kwargs: dict[str, Any] = {
        "api_key": settings.api_key,
        "timeout": settings.timeout_seconds,
        "max_retries": 0,
    }
    if settings.base_url:
        kwargs["base_url"] = settings.base_url
    return OpenAI(**kwargs)


def _value(source: Any, name: str) -> Any:
    """同时兼容 SDK 对象与测试中的普通字典。"""
    if source is None:
        return None
    if isinstance(source, dict):
        return source.get(name)
    return getattr(source, name, None)


def _token_usage(usage: Any, api_mode: str) -> tuple[int | None, int | None, int | None]:
    """把两类接口的 token 字段统一成 input/output/total。"""
    if api_mode == "responses":
        input_tokens = _value(usage, "input_tokens")
        output_tokens = _value(usage, "output_tokens")
    else:
        input_tokens = _value(usage, "prompt_tokens")
        output_tokens = _value(usage, "completion_tokens")
    return input_tokens, output_tokens, _value(usage, "total_tokens")


def _native_response_format(schema: dict[str, Any], name: str) -> dict[str, Any]:
    """构造 Responses API 的原生 JSON Schema 配置。"""
    return {
        "format": {
            "type": "json_schema",
            "name": name,
            "schema": schema,
            "strict": True,
        }
    }


def _native_chat_format(schema: dict[str, Any], name: str) -> dict[str, Any]:
    """构造 Chat Completions 的原生 JSON Schema 配置。"""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "schema": schema,
            "strict": True,
        },
    }


def call_llm(
    client: Any,
    settings: LLMSettings,
    request: CallRequest,
    output_schema: dict[str, Any],
) -> CallResult:
    """执行一次明确模式的调用；失败只记录，不重试也不切换接口。"""
    started = time.perf_counter()
    try:
        if settings.api_mode == "responses":
            kwargs: dict[str, Any] = {
                "model": request.model,
                "instructions": request.system_prompt,
                "input": request.user_prompt,
            }
            if settings.schema_mode == "native":
                kwargs["text"] = _native_response_format(output_schema, request.prompt_version)
            response = client.responses.create(**kwargs)
            raw_response = _value(response, "output_text")
        else:
            kwargs = {
                "model": request.model,
                "messages": [
                    {"role": "system", "content": request.system_prompt},
                    {"role": "user", "content": request.user_prompt},
                ],
            }
            if settings.schema_mode == "native":
                kwargs["response_format"] = _native_chat_format(output_schema, request.prompt_version)
            response = client.chat.completions.create(**kwargs)
            choices = _value(response, "choices") or []
            message = _value(choices[0], "message") if choices else None
            raw_response = _value(message, "content")

        latency_ms = round((time.perf_counter() - started) * 1000)
        input_tokens, output_tokens, total_tokens = _token_usage(
            _value(response, "usage"), settings.api_mode
        )
        request_id = _value(response, "_request_id") or _value(response, "request_id")
        if not isinstance(raw_response, str) or not raw_response.strip():
            return CallResult(
                status="empty_response",
                raw_response=None,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
                request_id=request_id,
                error_type="empty_response",
                sanitized_error="接口返回了空文本。",
            )
        return CallResult(
            status="success",
            raw_response=raw_response,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            request_id=request_id,
            error_type=None,
            sanitized_error=None,
        )
    except Exception as exc:  # SDK 与兼容服务可能抛出不同异常，因此在适配器边界统一处理。
        latency_ms = round((time.perf_counter() - started) * 1000)
        return CallResult(
            status="api_error",
            raw_response=None,
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            latency_ms=latency_ms,
            request_id=getattr(exc, "request_id", None),
            error_type=type(exc).__name__,
            sanitized_error=sanitize_error(
                exc,
                tuple(value for value in (settings.api_key, settings.base_url) if value),
            ),
        )

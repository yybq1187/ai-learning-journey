"""阶段六 Codex CLI 分层执行遥测。

默认执行器使用独立线程持续读取 stdout/stderr，以区分首事件、空闲与总时长超时。
公开报告只使用 :func:`public_telemetry` 返回的安全字段；完整输出仍只存在于本地临时
目录和 Git 忽略日志中。
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from codex_cli import (
    CODEX_REASONING_EFFORTS,
    TOOL_ITEM_TYPES,
    build_codex_prompt,
    discover_codex_executable,
    discover_codex_provider_name,
)
from llm_api import CallRequest, CallResult, sanitize_error
from settings import LLMSettings


TimeoutLayer = Literal[
    "process_launch_timeout", "first_event_timeout", "idle_output_timeout",
    "total_execution_timeout", "unknown_timeout",
]


@dataclass(frozen=True)
class TelemetryTimeoutPolicy:
    process_launch_seconds: float
    first_event_seconds: float
    idle_output_seconds: float
    total_execution_seconds: float

    @classmethod
    def from_total(cls, total_seconds: float) -> "TelemetryTimeoutPolicy":
        return cls(
            process_launch_seconds=min(10.0, total_seconds),
            first_event_seconds=min(60.0, total_seconds),
            idle_output_seconds=min(120.0, total_seconds),
            total_execution_seconds=total_seconds,
        )


@dataclass(frozen=True)
class CodexExecutionTelemetry:
    process_started: bool
    process_launch_ms: int | None
    first_event_ms: int | None
    last_event_ms: int | None
    event_count: int
    stdout_bytes: int
    stderr_bytes: int
    total_latency_ms: int
    timeout_layer: TimeoutLayer | None
    exit_code_category: str
    partial_output_observed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MonitoredProcessResult:
    stdout: str
    stderr: str
    returncode: int | None
    final_message: str
    telemetry: CodexExecutionTelemetry


@dataclass(frozen=True)
class Stage6CodexOutcome:
    result: CallResult
    telemetry: CodexExecutionTelemetry


Executor = Callable[[list[str], str, Path, Path, dict[str, str], TelemetryTimeoutPolicy], MonitoredProcessResult]


def public_telemetry(telemetry: CodexExecutionTelemetry) -> dict[str, Any]:
    """只返回不会暴露命令、目录、请求或原始输出的公开遥测。"""
    return {
        "process_started": telemetry.process_started,
        "first_event_observed": telemetry.first_event_ms is not None,
        "partial_output_observed": telemetry.partial_output_observed,
        "event_count": telemetry.event_count,
        "latency_ms": telemetry.total_latency_ms,
        "timeout_layer": telemetry.timeout_layer,
        "exit_code_category": telemetry.exit_code_category,
    }


def _reader(stream: Any, name: str, events: queue.Queue[tuple[str, str, float]]) -> None:
    try:
        for line in iter(stream.readline, ""):
            events.put((name, line, time.perf_counter()))
    finally:
        events.put((name, "", time.perf_counter()))


def _terminate_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2)


def execute_monitored(
    command: list[str], prompt: str, workdir: Path, output_path: Path,
    child_env: dict[str, str], policy: TelemetryTimeoutPolicy,
) -> MonitoredProcessResult:
    started = time.perf_counter()
    launch_started = started
    process: subprocess.Popen[str] | None = None
    try:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", cwd=str(workdir), env=child_env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except Exception as exc:
        elapsed = round((time.perf_counter() - started) * 1000)
        telemetry = CodexExecutionTelemetry(
            False, elapsed, None, None, 0, 0, len(str(exc).encode("utf-8")), elapsed,
            "process_launch_timeout" if (time.perf_counter() - launch_started) >= policy.process_launch_seconds else None,
            "launch_error", False,
        )
        return MonitoredProcessResult("", str(exc), None, "", telemetry)
    launch_ms = round((time.perf_counter() - launch_started) * 1000)
    assert process.stdin is not None and process.stdout is not None and process.stderr is not None
    process.stdin.write(prompt)
    process.stdin.close()
    event_queue: queue.Queue[tuple[str, str, float]] = queue.Queue()
    threads = [
        threading.Thread(target=_reader, args=(process.stdout, "stdout", event_queue), daemon=True),
        threading.Thread(target=_reader, args=(process.stderr, "stderr", event_queue), daemon=True),
    ]
    for thread in threads:
        thread.start()
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    first_event_ms: int | None = None
    last_event_ms: int | None = None
    event_count = 0
    last_output_at = started
    timeout_layer: TimeoutLayer | None = None
    streams_closed = 0
    while process.poll() is None or streams_closed < 2:
        now = time.perf_counter()
        total_elapsed = now - started
        if first_event_ms is None and total_elapsed >= policy.first_event_seconds:
            timeout_layer = "first_event_timeout"
            break
        if first_event_ms is not None and now - last_output_at >= policy.idle_output_seconds:
            timeout_layer = "idle_output_timeout"
            break
        if total_elapsed >= policy.total_execution_seconds:
            timeout_layer = "total_execution_timeout"
            break
        try:
            stream_name, line, observed_at = event_queue.get(timeout=0.05)
        except queue.Empty:
            continue
        if not line:
            streams_closed += 1
            continue
        last_output_at = observed_at
        relative_ms = round((observed_at - started) * 1000)
        if first_event_ms is None:
            first_event_ms = relative_ms
        last_event_ms = relative_ms
        if stream_name == "stdout":
            stdout_lines.append(line)
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                event_count += 1
        else:
            stderr_lines.append(line)
    if timeout_layer is not None:
        _terminate_process(process)
    else:
        process.wait()
    for thread in threads:
        thread.join(timeout=0.2)
    stdout = "".join(stdout_lines)
    stderr = "".join(stderr_lines)
    final_message = output_path.read_text(encoding="utf-8").strip() if output_path.is_file() else ""
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    returncode = process.returncode
    category = "timeout" if timeout_layer else ("success" if returncode == 0 else "nonzero_exit")
    telemetry = CodexExecutionTelemetry(
        True, launch_ms, first_event_ms, last_event_ms, event_count,
        len(stdout.encode("utf-8")), len(stderr.encode("utf-8")), elapsed_ms,
        timeout_layer, category, bool(stdout or stderr or final_message),
    )
    return MonitoredProcessResult(stdout, stderr, returncode, final_message, telemetry)


def _event_details(stdout: str) -> tuple[str | None, dict[str, Any], list[str]]:
    thread_id: str | None = None
    usage: dict[str, Any] = {}
    tools: list[str] = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "thread.started" and isinstance(event.get("thread_id"), str):
            thread_id = event["thread_id"]
        if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
            usage = event["usage"]
        item = event.get("item")
        if isinstance(item, dict) and item.get("type") in TOOL_ITEM_TYPES:
            tools.append(str(item["type"]))
    return thread_id, usage, sorted(set(tools))


def _integer(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def call_codex_cli_stage6(
    settings: LLMSettings, request: CallRequest, output_schema: dict[str, Any], *,
    executable: str | None = None, reasoning_effort: str = "low",
    timeout_policy: TelemetryTimeoutPolicy | None = None, executor: Executor = execute_monitored,
) -> Stage6CodexOutcome:
    started = time.perf_counter()
    sensitive = tuple(value for value in (settings.api_key, settings.base_url) if value)
    empty = CodexExecutionTelemetry(False, None, None, None, 0, 0, 0, 0, None, "not_started", False)
    try:
        if reasoning_effort not in CODEX_REASONING_EFFORTS:
            raise ValueError("Codex reasoning_effort 无效。")
        codex = executable or discover_codex_executable()
        provider = discover_codex_provider_name()
        policy = timeout_policy or TelemetryTimeoutPolicy.from_total(settings.timeout_seconds)
        with tempfile.TemporaryDirectory(prefix="math-llm-stage6-") as directory:
            workdir = Path(directory)
            schema_path = workdir / "output.schema.json"
            output_path = workdir / "last_message.json"
            schema_path.write_text(json.dumps(output_schema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            command = [
                codex, "--model", request.model, "--sandbox", "read-only",
                "--ask-for-approval", "never", "--config", "shell_environment_policy.inherit=none",
                "--config", f'model_reasoning_effort="{reasoning_effort}"',
            ]
            if provider:
                command.extend([
                    "--config", f"model_providers.{provider}.request_max_retries=0",
                    "--config", f"model_providers.{provider}.stream_max_retries=0",
                ])
            command.extend([
                "--cd", str(workdir), "exec", "--skip-git-repo-check", "--ephemeral",
                "--output-schema", str(schema_path), "--output-last-message", str(output_path),
                "--color", "never", "--json", "-",
            ])
            child_env = {name: value for name, value in os.environ.items() if not name.startswith("MATH_LLM_")}
            monitored = executor(command, build_codex_prompt(request), workdir, output_path, child_env, policy)
            telemetry = monitored.telemetry
            thread_id, usage, tools = _event_details(monitored.stdout)
            if telemetry.timeout_layer:
                result = CallResult(
                    "api_error", None, None, None, None, telemetry.total_latency_ms, thread_id,
                    "CodexCliTimeout", f"Codex CLI 超时层：{telemetry.timeout_layer}。",
                )
            elif monitored.returncode != 0:
                diagnostic = (monitored.stderr or monitored.stdout or "Codex CLI 执行失败。")[-1000:]
                result = CallResult(
                    "api_error", None, None, None, None, telemetry.total_latency_ms, thread_id,
                    "CodexCliError", sanitize_error(diagnostic, sensitive),
                )
            elif tools:
                result = CallResult(
                    "api_error", None, None, None, None, telemetry.total_latency_ms, thread_id,
                    "CodexToolUseDetected", "Codex 运行中出现实验禁止的工具项目：" + "、".join(tools) + "。",
                )
            else:
                input_tokens = _integer(usage.get("input_tokens"))
                output_tokens = _integer(usage.get("output_tokens"))
                total_tokens = _integer(usage.get("total_tokens"))
                if total_tokens is None and input_tokens is not None and output_tokens is not None:
                    total_tokens = input_tokens + output_tokens
                if not monitored.final_message:
                    result = CallResult(
                        "empty_response", None, input_tokens, output_tokens, total_tokens,
                        telemetry.total_latency_ms, thread_id, "empty_response", "Codex CLI 没有写出最终回答。",
                    )
                else:
                    result = CallResult(
                        "success", monitored.final_message, input_tokens, output_tokens, total_tokens,
                        telemetry.total_latency_ms, thread_id, None, None,
                    )
            return Stage6CodexOutcome(result, telemetry)
    except Exception as exc:
        elapsed = round((time.perf_counter() - started) * 1000)
        telemetry = CodexExecutionTelemetry(False, None, None, None, 0, 0, 0, elapsed, None, "launch_error", False)
        return Stage6CodexOutcome(
            CallResult("api_error", None, None, None, None, elapsed, None, type(exc).__name__, sanitize_error(exc, sensitive)),
            telemetry,
        )

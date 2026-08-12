"""通过 Codex 官方 CLI 执行隔离的单题数学回答。

有些兼容服务会拒绝普通 OpenAI SDK 请求，只允许 Codex 官方客户端。这个适配器
不伪造请求头，也不把密钥放进命令行；它复用本机已经登录的 Codex，并把最终回答
转换为项目原有的 ``CallResult``。由于 Codex 自带系统指令，这一路径会在实验报告
中单独标记，不能与“直接 API 调用”混为一谈。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any, Callable

from llm_api import CallRequest, CallResult, sanitize_error
from settings import LLMSettings


Runner = Callable[..., subprocess.CompletedProcess[str]]

# Codex JSONL 中只有这些项目表示模型实际调用了外部工具。reasoning 与
# agent_message 属于正常生成过程，不计入工具使用。
TOOL_ITEM_TYPES = {
    "command_execution",
    "file_change",
    "mcp_tool_call",
    "web_search",
    "tool_call",
}
CODEX_REASONING_EFFORTS = {"low", "medium", "high", "xhigh", "max"}


def discover_codex_executable() -> str:
    """寻找可直接启动的 Codex；Windows 优先使用 cmd，避开 ps1 与应用包权限。"""
    if os.name == "nt":
        # VS Code 的官方 Codex 扩展会附带与扩展版本同步的可执行文件。它通常比
        # PATH 中遗留的 npm CLI 更新，也不会遇到 WindowsApps 的启动权限问题。
        extension_root = Path.home() / ".vscode" / "extensions"
        extension_binaries = sorted(
            extension_root.glob("openai.chatgpt-*/bin/windows-x86_64/codex.exe"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if extension_binaries:
            return str(extension_binaries[0])
    # WindowsApps 内的 codex.exe 可能能被外壳发现，却不允许普通子进程直接启动；
    # npm 提供的 codex.cmd 不受 PowerShell 脚本执行策略影响，也能由 subprocess 调用。
    candidates = ("codex.cmd", "codex.exe", "codex") if os.name == "nt" else ("codex",)
    for candidate in candidates:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    raise FileNotFoundError("没有找到 Codex CLI，请先确认 Codex 已安装并能在终端运行。")


def discover_codex_provider_name() -> str | None:
    """读取非敏感的 provider 键名，用它关闭 Codex 内部网络重试。"""
    codex_home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    config_path = codex_home / "config.toml"
    if not config_path.is_file():
        return None
    data = tomllib.loads(config_path.read_text(encoding="utf-8"))
    provider = data.get("model_provider")
    if not isinstance(provider, str) or not provider:
        return None
    if any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in provider):
        raise ValueError("Codex model_provider 名称包含不安全字符，无法构造重试配置。")
    return provider


def build_codex_prompt(request: CallRequest) -> str:
    """把应用层 system/user 消息明确分隔后交给 Codex 的单轮任务。"""
    return "\n".join([
        "你正在执行一个隔离的数学回答实验。",
        "只回答下面的数学任务；不要读取本地文件，不要运行命令，不要调用任何工具，也不要修改文件。",
        "最终回复只能是满足给定 JSON Schema 的 JSON 对象，不要添加 Markdown 代码围栏或额外说明。",
        "",
        "===== 应用层系统提示词 =====",
        request.system_prompt,
        "",
        "===== 应用层用户提示词 =====",
        request.user_prompt,
    ])


def _parse_events(stdout: str) -> list[dict[str, Any]]:
    """读取 Codex ``--json`` 输出；无法解析的诊断行留给 stderr 处理。"""
    events: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _event_details(events: list[dict[str, Any]]) -> tuple[str | None, dict[str, Any], list[str]]:
    """提取线程 ID、最终 token 用量，并检查是否违反了“不使用工具”的约束。"""
    thread_id: str | None = None
    usage: dict[str, Any] = {}
    used_tools: list[str] = []
    for event in events:
        if event.get("type") == "thread.started" and isinstance(event.get("thread_id"), str):
            thread_id = event["thread_id"]
        if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
            usage = event["usage"]
        item = event.get("item")
        if isinstance(item, dict) and item.get("type") in TOOL_ITEM_TYPES:
            used_tools.append(str(item["type"]))
    return thread_id, usage, sorted(set(used_tools))


def _integer_or_none(value: Any) -> int | None:
    """只接受非布尔整数，避免把异常的 CLI 字段写成伪造 token 数。"""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def call_codex_cli(
    settings: LLMSettings,
    request: CallRequest,
    output_schema: dict[str, Any],
    *,
    executable: str | None = None,
    reasoning_effort: str = "low",
    runner: Runner = subprocess.run,
) -> CallResult:
    """用 Codex CLI 执行一次请求；不重试、不隐式切回 OpenAI SDK。"""
    started = time.perf_counter()
    sensitive_values = tuple(
        value for value in (settings.api_key, settings.base_url) if value
    )
    try:
        if reasoning_effort not in CODEX_REASONING_EFFORTS:
            raise ValueError("Codex reasoning_effort 必须是 low、medium、high、xhigh 或 max。")
        codex = executable or discover_codex_executable()
        provider_name = discover_codex_provider_name()
        prompt = build_codex_prompt(request)
        with tempfile.TemporaryDirectory(prefix="math-llm-codex-") as directory:
            workdir = Path(directory)
            schema_path = workdir / "output.schema.json"
            output_path = workdir / "last_message.json"
            schema_path.write_text(
                json.dumps(output_schema, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            command = [
                codex,
                "--model",
                request.model,
                "--sandbox",
                "read-only",
                "--ask-for-approval",
                "never",
                "--config",
                "shell_environment_policy.inherit=none",
                "--config",
                f'model_reasoning_effort="{reasoning_effort}"',
            ]
            if provider_name:
                # Codex CLI 本身默认会重试断开的网络流；阶段二要求不静默增加请求，
                # 因此把当前 provider 的普通请求与流式重试都显式设为 0。
                command.extend([
                    "--config",
                    f"model_providers.{provider_name}.request_max_retries=0",
                    "--config",
                    f"model_providers.{provider_name}.stream_max_retries=0",
                ])
            command.extend([
                "--cd",
                str(workdir),
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "--output-schema",
                str(schema_path),
                "--output-last-message",
                str(output_path),
                "--color",
                "never",
                "--json",
                "-",
            ])
            # 项目 .env 的变量只供当前 Python 进程读取。Codex 使用自己已经配置的
            # 官方认证；从子进程环境移除这些变量，可以避免它们被模型工具看到。
            child_env = {
                name: value
                for name, value in os.environ.items()
                if not name.startswith("MATH_LLM_")
            }
            completed = runner(
                command,
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(workdir),
                env=child_env,
                timeout=settings.timeout_seconds,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            events = _parse_events(completed.stdout or "")
            thread_id, usage, used_tools = _event_details(events)
            latency_ms = round((time.perf_counter() - started) * 1000)

            if completed.returncode != 0:
                diagnostic = completed.stderr or completed.stdout or "Codex CLI 执行失败。"
                # CLI 启动时可能先输出大量非致命插件警告。优先保留末尾诊断，避免
                # 1000 字符脱敏上限只留下警告而丢失真正导致非零退出的错误。
                diagnostic = diagnostic[-1000:]
                return CallResult(
                    "api_error", None, None, None, None, latency_ms, thread_id,
                    "CodexCliError", sanitize_error(diagnostic, sensitive_values),
                )
            if used_tools:
                return CallResult(
                    "api_error", None, None, None, None, latency_ms, thread_id,
                    "CodexToolUseDetected",
                    "Codex 运行中出现了被实验禁止的工具项目：" + "、".join(used_tools) + "。",
                )

            raw_response = output_path.read_text(encoding="utf-8").strip() if output_path.is_file() else ""
            input_tokens = _integer_or_none(usage.get("input_tokens"))
            output_tokens = _integer_or_none(usage.get("output_tokens"))
            total_tokens = _integer_or_none(usage.get("total_tokens"))
            if total_tokens is None and input_tokens is not None and output_tokens is not None:
                total_tokens = input_tokens + output_tokens
            if not raw_response:
                return CallResult(
                    "empty_response", None, input_tokens, output_tokens, total_tokens,
                    latency_ms, thread_id, "empty_response", "Codex CLI 没有写出最终回答。",
                )
            return CallResult(
                "success", raw_response, input_tokens, output_tokens, total_tokens,
                latency_ms, thread_id, None, None,
            )
    except subprocess.TimeoutExpired:
        latency_ms = round((time.perf_counter() - started) * 1000)
        return CallResult(
            "api_error", None, None, None, None, latency_ms, None,
            "CodexCliTimeout", f"Codex CLI 在 {settings.timeout_seconds:g} 秒内没有完成。",
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - started) * 1000)
        return CallResult(
            "api_error", None, None, None, None, latency_ms, None,
            type(exc).__name__, sanitize_error(exc, sensitive_values),
        )

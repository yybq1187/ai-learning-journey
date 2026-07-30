"""为 Streamlit 提供不依赖界面的数据加载与单题调用函数。

把业务逻辑放在独立模块后，自动测试可以证明离线启动、信息隐藏和单题调用边界，
而不需要模拟浏览器点击。界面层只负责展示这些已经过测试的普通字典。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from experiment_reporting import DEFAULT_PUBLIC_RESULTS_PATH, DEFAULT_SUMMARY_PATH
from codex_cli import discover_codex_executable
from run_experiment import build_experiment_items, execute_items
from run_logging import experiment_log_path, load_run_records
from settings import LLMSettings


def load_public_experiment(
    results_path: Path = DEFAULT_PUBLIC_RESULTS_PATH,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """读取脱敏公开结果；文件不存在时返回空状态而不是要求 ``.env``。"""
    records: list[dict[str, Any]] = []
    if results_path.is_file():
        records = [
            json.loads(line)
            for line in results_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
    return records, summary


def task_for_display(task: dict[str, Any]) -> dict[str, str]:
    """只返回界面允许显示的任务字段，主动排除参考答案和关键词。"""
    return {
        "task_id": task["id"],
        "topic": task["topic"],
        "difficulty": task["difficulty"],
        "question": task["question"],
    }


def build_live_preview(
    task: dict[str, Any],
    variant: Literal["baseline", "retrieval"],
    settings: LLMSettings,
    execution_backend: Literal["openai_sdk", "codex_cli"] = "openai_sdk",
) -> dict[str, Any]:
    """生成调用前预览，只暴露模型、模式和检索上下文，不显示敏感配置。"""
    items = build_experiment_items([task], variant)
    item = items[0]
    return {
        "task": task_for_display(task),
        "variant": variant,
        "execution_backend": execution_backend,
        "model": settings.model or "未配置",
        "provider_label": settings.provider_label or "未配置",
        "api_mode": settings.api_mode,
        "schema_mode": settings.schema_mode,
        "contexts": item.contexts,
        "api_key_configured": bool(settings.api_key),
        "base_url_configured": bool(settings.base_url),
        "codex_cli_available": codex_cli_available(),
    }


def codex_cli_available() -> bool:
    """只报告本机是否能找到 Codex，不把绝对路径显示在界面或公开报告。"""
    try:
        discover_codex_executable()
    except FileNotFoundError:
        return False
    return True


def run_single_live_call(
    task: dict[str, Any],
    variant: Literal["baseline", "retrieval"],
    settings: LLMSettings,
    *,
    fee_acknowledged: bool,
    client: Any | None = None,
    execution_backend: Literal["openai_sdk", "codex_cli"] = "openai_sdk",
    codex_reasoning_effort: str = "low",
) -> dict[str, Any]:
    """最多执行一个实验项，并返回刚写入本地日志的脱敏展示结果。"""
    if not fee_acknowledged:
        raise ValueError("需要先确认了解此次操作可能产生 API 费用。")
    experiment_id = "stage2-live-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    item = build_experiment_items([task], variant)
    log_path = experiment_log_path(experiment_id)
    summary = execute_items(
        item,
        settings,
        experiment_id,
        log_path,
        resume=False,
        retry_failed=False,
        limit=1,
        client=client,
        execution_backend=execution_backend,
        codex_reasoning_effort=codex_reasoning_effort,
    )
    records = load_run_records(log_path)
    if not records:
        raise RuntimeError("单题调用没有写入本地日志。")
    record = records[-1]
    return {
        "execution": {key: value for key, value in summary.items() if key != "log_path"},
        "task": task_for_display(task),
        "variant": variant,
        "call_status": record.get("call_status"),
        "latency_ms": record.get("latency_ms"),
        "token_usage": record.get("token_usage"),
        "parsed_response": record.get("parsed_response"),
        "structure_errors": record.get("structure_errors"),
        "evaluation": record.get("evaluation"),
        "sanitized_error": record.get("sanitized_error"),
        "cost_note": record.get("cost_note"),
    }

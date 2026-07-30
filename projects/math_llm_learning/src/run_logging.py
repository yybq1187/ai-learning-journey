"""把每次真实调用立即追加到本地 JSONL，并提供安全的恢复索引。"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

from llm_api import CallRequest, CallResult
from settings import LLMSettings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = PROJECT_ROOT / "artifacts" / "runs"


def experiment_log_path(experiment_id: str, runs_dir: Path = DEFAULT_RUNS_DIR) -> Path:
    """把实验 ID 限制为安全文件名，避免意外写出 ``artifacts/runs``。"""
    if not experiment_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in experiment_id):
        raise ValueError("experiment_id 只能包含英文、数字、连字符和下划线。")
    return runs_dir / f"{experiment_id}.jsonl"


def load_run_records(path: Path) -> list[dict[str, Any]]:
    """读取已有恢复日志；损坏行直接报错，避免在未知状态下重复付费调用。"""
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"实验日志第 {line_number} 行不是有效 JSON，已停止恢复。") from exc
        if not isinstance(record, dict):
            raise ValueError(f"实验日志第 {line_number} 行不是 JSON 对象，已停止恢复。")
        records.append(record)
    return records


def append_run_record(path: Path, record: dict[str, Any]) -> None:
    """追加单条记录并刷新到磁盘，使中断后的已完成项可被 ``--resume`` 发现。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def run_key(record: dict[str, Any]) -> tuple[str, str, str]:
    """返回一次实验项的稳定唯一键。"""
    return record["experiment_id"], record["task_id"], record["variant"]


def existing_statuses(records: Iterable[dict[str, Any]]) -> dict[tuple[str, str, str], str]:
    """索引已有状态；若同一键出现多次，以最后一条记录为准。"""
    return {run_key(record): str(record.get("call_status")) for record in records}


def _cost_details(result: CallResult, settings: LLMSettings) -> tuple[dict[str, str] | None, str]:
    """只在单价和 token 同时存在时计算费用，不对缺失数据作估算。"""
    if not settings.prices_ready:
        return None, "未配置价格，无法计算费用。"
    if result.input_tokens is None or result.output_tokens is None:
        return None, "本次调用没有完整 token 用量，无法计算费用。"
    assert settings.input_price_per_million is not None
    assert settings.output_price_per_million is not None
    input_cost = Decimal(result.input_tokens) * settings.input_price_per_million / Decimal(1_000_000)
    output_cost = Decimal(result.output_tokens) * settings.output_price_per_million / Decimal(1_000_000)
    return {
        "currency_note": "金额单位与用户填写单价时采用的币种一致。",
        "input_price_per_million": str(settings.input_price_per_million),
        "output_price_per_million": str(settings.output_price_per_million),
        "input_cost": str(input_cost),
        "output_cost": str(output_cost),
        "total_cost": str(input_cost + output_cost),
    }, "费用按用户配置的每百万 token 单价计算。"


def build_run_record(
    request: CallRequest,
    result: CallResult,
    settings: LLMSettings,
    parsed_response: dict[str, Any] | None,
    structure_errors: list[str],
    evaluation: dict[str, Any] | None = None,
    execution_backend: str = "openai_sdk",
    backend_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """把调用、解析和评测拼成完整本地记录；不保存密钥或 base URL。"""
    cost, cost_note = _cost_details(result, settings)
    return {
        "experiment_id": request.experiment_id,
        "run_id": str(uuid.uuid4()),
        "task_id": request.task_id,
        "variant": request.variant,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": request.model,
        "provider_label": settings.provider_label,
        "execution_backend": execution_backend,
        "backend_details": backend_details or {},
        "api_mode": settings.api_mode,
        "schema_mode": (
            "codex_output_schema" if execution_backend == "codex_cli" else settings.schema_mode
        ),
        "prompt_version": request.prompt_version,
        "prompt_fingerprint": request.prompt_fingerprint,
        "allowed_source_ids": request.allowed_source_ids,
        "call_status": result.status,
        "latency_ms": result.latency_ms,
        "token_usage": {
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "total_tokens": result.total_tokens,
        },
        "request_id": result.request_id,
        "raw_response": result.raw_response,
        "parsed_response": parsed_response,
        "structure_errors": structure_errors,
        "error_type": result.error_type,
        "sanitized_error": result.sanitized_error,
        "evaluation": evaluation,
        "cost": cost,
        "cost_note": cost_note,
        # 记录公开配置快照时只有布尔状态，不会序列化敏感值。
        "configuration": settings.public_summary(),
    }

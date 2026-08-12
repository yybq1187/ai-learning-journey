"""为阶段五 Streamlit v3 提供安全的离线读取和单题探索性调用。

离线函数只读取可提交的脱敏结果。实时函数必须得到显式确认，并把完整记录写入
Git 忽略目录；它不属于冻结的 50 项实验，也不会覆盖正式实验 ID。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from codex_cli import call_codex_cli, discover_codex_executable
from llm_api import CallRequest, CallResult
from run_logging import append_run_record, build_run_record, experiment_log_path
from settings import LLMSettings, require_model_setting
from stage5_experiment import (
    DEFAULT_PUBLIC_RESULTS,
    DEFAULT_PUBLIC_SUMMARY,
    REASONING_EFFORT,
    PreparedStage5Item,
    _parse_and_evaluate,
    build_request,
    load_prepared_items,
)
from task_data_v3 import to_model_input


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"
SUPPORT_REVIEW = REPORTS / "stage5_citation_support_review.json"
SUPPORT_RECORDS = PROJECT_ROOT / "data" / "audits" / "stage5_citation_support_review.jsonl"
POSTHOC_REPORT = REPORTS / "stage5_posthoc_format_diagnostic.json"
REPLAY_REPORT = REPORTS / "stage4_v3_replay.json"

Adapter = Callable[[LLMSettings, CallRequest, dict[str, Any], PreparedStage5Item], CallResult]
PRIVATE_KEYS = {
    "reference_value", "evaluation_method", "absolute_tolerance", "concept_groups",
    "matched_concept_groups", "missing_concept_groups", "reference_normalized", "reference",
    "accepted_surface_forms", "expected_source_ids", "expected_evidence_unit_ids",
    "tool_contract", "required_keywords", "request_id", "raw_response",
}


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_stage5_public(
    results_path: Path = DEFAULT_PUBLIC_RESULTS,
    summary_path: Path = DEFAULT_PUBLIC_SUMMARY,
) -> dict[str, Any]:
    """返回可在没有 ``.env``、报告或本地日志时展示的离线状态。"""

    return {
        "records": _read_jsonl(results_path),
        "summary": _read_json(summary_path),
        "support_summary": _read_json(SUPPORT_REVIEW),
        "support_records": _read_jsonl(SUPPORT_RECORDS),
        "posthoc": _read_json(POSTHOC_REPORT),
        "stage4_replay": _read_json(REPLAY_REPORT),
    }


def codex_cli_available() -> bool:
    try:
        discover_codex_executable()
    except FileNotFoundError:
        return False
    return True


def _safe_for_display(value: Any) -> Any:
    """递归移除参考答案、预期来源、请求 ID 和其他内部评测字段。"""

    if isinstance(value, dict):
        return {
            key: _safe_for_display(item)
            for key, item in value.items()
            if key not in PRIVATE_KEYS
        }
    if isinstance(value, list):
        return [_safe_for_display(item) for item in value]
    return value


def _prepared_map() -> tuple[dict[tuple[str, str], PreparedStage5Item], dict[str, list[str]]]:
    _, items, all_units = load_prepared_items()
    return {(item.task["task_id"], item.variant): item for item in items}, all_units


def task_for_display(task: dict[str, Any]) -> dict[str, Any]:
    """只返回计划中允许模型看到的任务投影。"""

    return to_model_input(task)


def build_stage5_live_preview(
    task_id: str,
    variant: str,
    settings: LLMSettings,
) -> dict[str, Any]:
    items, _ = _prepared_map()
    item = items.get((task_id, variant))
    if item is None:
        raise ValueError("当前任务没有该阶段五变体。")
    tool_plan = None
    if item.tool_evidence:
        tool_plan = {
            "evidence_id": item.tool_evidence.get("evidence_id"),
            "tool_name": item.tool_evidence.get("tool_name"),
            "status": item.tool_evidence.get("status"),
            "normalized_input": item.tool_evidence.get("normalized_input"),
            "assumptions": item.tool_evidence.get("assumptions"),
        }
    return {
        "task": task_for_display(item.task),
        "variant": variant,
        "model": settings.model or "未配置",
        "execution_backend": "codex_cli",
        "reasoning_effort": REASONING_EFFORT,
        "codex_cli_available": codex_cli_available(),
        "contexts": _safe_for_display(item.contexts),
        # 调用前不展示 result_value，避免工具结果直接成为界面上的答案提示。
        "tool_plan": tool_plan,
        "call_count": 1,
        "experiment_boundary": "探索性调用，不属于冻结的 50 项实验",
    }


def run_single_stage5_live_call(
    task_id: str,
    variant: str,
    settings: LLMSettings,
    *,
    call_acknowledged: bool,
    adapter: Adapter | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """执行恰好一个探索性调用，并返回不含内部评测字段的结果。"""

    if not call_acknowledged:
        raise ValueError("需要先确认了解此次操作会发起一次真实模型调用。")
    require_model_setting(settings)
    items, all_units = _prepared_map()
    item = items.get((task_id, variant))
    if item is None:
        raise ValueError("当前任务没有该阶段五变体。")
    timestamp = now or datetime.now(timezone.utc)
    experiment_id = "stage5-exploratory-ui-" + timestamp.strftime("%Y%m%dT%H%M%S%fZ")
    assert settings.model is not None
    request, schema = build_request(experiment_id, settings.model, item)
    result = adapter(settings, request, schema, item) if adapter else call_codex_cli(
        settings, request, schema, reasoning_effort=REASONING_EFFORT
    )
    parsed, evaluation = _parse_and_evaluate(item, result, all_units)
    record = build_run_record(
        request, result, settings,
        parsed.answer if parsed else None,
        parsed.errors if parsed else [],
        evaluation,
        execution_backend="codex_cli",
        backend_details={
            "codex_reasoning_effort": REASONING_EFFORT,
            "stage": 5,
            "mode": "exploratory_single_live",
        },
    )
    record.update({
        "retrieval_source_ids": item.allowed_source_ids,
        "provided_evidence_unit_ids": item.provided_unit_ids,
        "tool_evidence": item.tool_evidence,
        "ui_single_call": True,
        "not_part_of_frozen_experiment": True,
    })
    append_run_record(experiment_log_path(experiment_id), record)
    return {
        "task": task_for_display(item.task),
        "variant": item.variant,
        "model": settings.model,
        "call_status": result.status,
        "latency_ms": result.latency_ms,
        "token_usage": record["token_usage"],
        "parsed_response": parsed.answer if parsed else None,
        "structure_errors": parsed.errors if parsed else [],
        "evaluation": _safe_for_display(evaluation),
        "retrieval_contexts": _safe_for_display(item.contexts),
        "tool_evidence": _safe_for_display(item.tool_evidence),
        "error_type": result.error_type,
        "sanitized_error": (
            "模型调用失败；详细脱敏诊断只保存在本地忽略日志。"
            if result.sanitized_error else None
        ),
        "local_log_saved": True,
        "call_count": 1,
        "experiment_boundary": "探索性调用，不属于冻结的 50 项实验",
    }

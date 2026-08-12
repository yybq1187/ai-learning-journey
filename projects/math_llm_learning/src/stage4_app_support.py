"""为阶段四 Streamlit v2 提供只读浏览与单题实时调用边界。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from codex_cli import call_codex_cli, discover_codex_executable
from llm_api import CallRequest, CallResult
from run_logging import append_run_record, build_run_record, experiment_log_path
from settings import LLMSettings, require_model_setting
from stage4_experiment import (
    DEFAULT_PUBLIC_RESULTS,
    DEFAULT_PUBLIC_SUMMARY,
    REASONING_EFFORT,
    PreparedStage4Item,
    _parse_and_evaluate,
    build_request,
    load_prepared_items,
)
from stage4_posthoc_format_diagnostic import DEFAULT_JSON_REPORT as POSTHOC_REPORT
from stage4_retrieval import DEFAULT_JSON_REPORT as RETRIEVAL_REPORT


PROJECT_ROOT = Path(__file__).resolve().parents[1]
Adapter = Callable[[LLMSettings, CallRequest, dict[str, Any], PreparedStage4Item], CallResult]
PRIVATE_DISPLAY_KEYS = {
    "reference_answer",
    "reference_expression",
    "required_keywords",
    "concept_groups",
    "matched_concept_groups",
    "missing_concept_groups",
    "expected_source_ids",
}


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def load_stage4_public(
    results_path: Path = DEFAULT_PUBLIC_RESULTS,
    summary_path: Path = DEFAULT_PUBLIC_SUMMARY,
) -> dict[str, Any]:
    """在没有 `.env`、报告或本地日志时仍返回可展示的离线状态。"""
    records = [
        json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] if results_path.is_file() else []
    return {
        "records": records,
        "summary": _read_json(summary_path),
        "retrieval": _read_json(RETRIEVAL_REPORT),
        "posthoc": _read_json(POSTHOC_REPORT),
    }


def load_historical_summaries() -> dict[str, dict[str, Any] | None]:
    """只读取阶段二、三的公开汇总，不读取历史原始日志。"""
    reports = PROJECT_ROOT / "reports"
    return {
        "stage2": _read_json(reports / "paired_experiment_summary.json"),
        "stage3": _read_json(reports / "stage3_paired_summary.json"),
    }


def task_for_display(task: dict[str, Any]) -> dict[str, str]:
    """主动排除 reference_answer、concept_groups 和 expected_source_ids。"""
    return {
        "task_id": task["id"],
        "topic": task["topic"],
        "difficulty": task["difficulty"],
        "task_type": task["task_type"],
        "question": task["question"],
    }


def codex_cli_available() -> bool:
    try:
        discover_codex_executable()
    except FileNotFoundError:
        return False
    return True


def _safe_for_display(value: Any) -> Any:
    """递归移除只用于内部评测、不能出现在实时界面的字段。"""

    if isinstance(value, dict):
        return {
            key: _safe_for_display(item)
            for key, item in value.items()
            if key not in PRIVATE_DISPLAY_KEYS
        }
    if isinstance(value, list):
        return [_safe_for_display(item) for item in value]
    return value


def _item_map() -> tuple[dict[tuple[str, str], PreparedStage4Item], set[str]]:
    _, items, known = load_prepared_items()
    return {(item.task["id"], item.variant): item for item in items}, known


def build_stage4_live_preview(
    task_id: str,
    variant: str,
    settings: LLMSettings,
) -> dict[str, Any]:
    items, _ = _item_map()
    item = items.get((task_id, variant))
    if item is None:
        raise ValueError("当前任务没有该阶段四变体。")
    return {
        "task": task_for_display(item.task),
        "variant": variant,
        "model": settings.model or "未配置",
        "execution_backend": "codex_cli",
        "reasoning_effort": REASONING_EFFORT,
        "codex_cli_available": codex_cli_available(),
        "contexts": item.contexts,
        # 调用前只展示工具计划，不提前展示确定性结果；结果会在调用完成后显示。
        "tool_evidence": (
            {
                "evidence_id": item.tool_evidence.get("evidence_id"),
                "tool_name": item.tool_evidence.get("tool_name"),
                "status": item.tool_evidence.get("status"),
                "normalized_input": item.tool_evidence.get("normalized_input"),
                "assumptions": item.tool_evidence.get("assumptions"),
            }
            if item.tool_evidence else None
        ),
        "call_count": 1,
    }


def run_single_stage4_live_call(
    task_id: str,
    variant: str,
    settings: LLMSettings,
    *,
    call_acknowledged: bool,
    adapter: Adapter | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """执行恰好一个探索性实验项，并把完整记录写入 Git 忽略目录。"""
    if not call_acknowledged:
        raise ValueError("需要先确认了解此次操作会发起一次真实模型调用。")
    require_model_setting(settings)
    items, known_source_ids = _item_map()
    item = items.get((task_id, variant))
    if item is None:
        raise ValueError("当前任务没有该阶段四变体。")
    timestamp = now or datetime.now(timezone.utc)
    experiment_id = "stage4-ui-" + timestamp.strftime("%Y%m%dT%H%M%S%fZ")
    assert settings.model is not None
    request, schema = build_request(experiment_id, settings.model, item)
    result = adapter(settings, request, schema, item) if adapter else call_codex_cli(
        settings, request, schema, reasoning_effort=REASONING_EFFORT
    )
    parsed, evaluation = _parse_and_evaluate(item, result, known_source_ids)
    record = build_run_record(
        request, result, settings,
        parsed.answer if parsed else None,
        parsed.errors if parsed else [],
        evaluation,
        execution_backend="codex_cli",
        backend_details={"codex_reasoning_effort": REASONING_EFFORT, "stage": 4, "mode": "single_live"},
    )
    record.update({
        "retrieval_source_ids": item.allowed_source_ids,
        "tool_evidence": item.tool_evidence,
        "ui_single_call": True,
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
        "retrieval_contexts": item.contexts,
        "tool_evidence": item.tool_evidence,
        "error_type": result.error_type,
        "sanitized_error": (
            "模型调用失败；详细脱敏诊断只保存在本地忽略日志。"
            if result.sanitized_error else None
        ),
        "local_log_saved": True,
        "call_count": 1,
    }

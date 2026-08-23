"""阶段六 Streamlit 的单题探索性真实调用边界。

正式 50 项实验已经冻结并完成。这里的调用必须逐次确认，使用独立 experiment ID，
每次最多一项，并写入 Git 忽略日志；它永远不会补写或覆盖正式实验。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from codex_cli import discover_codex_executable
from evaluation_v4 import evaluate_typed_answer_v4
from llm_api import CallRequest
from run_logging import append_run_record, experiment_log_path
from settings import LLMSettings, require_model_setting
from stage6_app_support import safe_for_display
from stage6_codex_telemetry import Stage6CodexOutcome, call_codex_cli_stage6
from stage6_experiment import (
    REASONING_EFFORT,
    PreparedStage6Item,
    build_stage6_request,
    load_prepared_stage6_items,
)
from structured_output_v4 import parse_structured_answer_v4
from task_data_v4 import load_and_validate_tasks_v4, to_model_input_v4


Caller = Callable[[LLMSettings, CallRequest, dict[str, Any], dict[str, Any]], Stage6CodexOutcome]


def _prepared_map() -> dict[tuple[str, str], PreparedStage6Item]:
    return {
        (item.task["task_id"], item.plan.variant): item
        for item in load_prepared_stage6_items()
    }


def _provided_units(item: PreparedStage6Item) -> dict[str, list[str]]:
    return {
        context["source_id"]: [unit["evidence_unit_id"] for unit in context["evidence_units"]]
        for context in item.contexts
    }


def codex_cli_available() -> bool:
    try:
        discover_codex_executable()
    except FileNotFoundError:
        return False
    return True


def build_stage6_live_preview(
    task_id: str, variant: str, settings: LLMSettings,
) -> dict[str, Any]:
    item = _prepared_map().get((task_id, variant))
    if item is None:
        raise ValueError("当前任务没有该阶段六变体。")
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
        "task": to_model_input_v4(item.task),
        "variant": variant,
        "model": settings.model or "未配置",
        "execution_backend": "codex_cli",
        "reasoning_effort": REASONING_EFFORT,
        "codex_cli_available": codex_cli_available(),
        "contexts": safe_for_display(item.contexts),
        "tool_plan": tool_plan,
        "call_count": 1,
        "experiment_boundary": "探索性调用，不属于或覆盖冻结的 50 项实验",
    }


def run_single_stage6_live_call(
    task_id: str, variant: str, settings: LLMSettings, *,
    call_acknowledged: bool, caller: Caller | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    if not call_acknowledged:
        raise ValueError("需要先确认了解此次操作会发起一次真实模型调用。")
    require_model_setting(settings)
    item = _prepared_map().get((task_id, variant))
    if item is None:
        raise ValueError("当前任务没有该阶段六变体。")
    timestamp = now or datetime.now(timezone.utc)
    experiment_id = "stage6-exploratory-ui-" + timestamp.strftime("%Y%m%dT%H%M%S%fZ")
    request = build_stage6_request(experiment_id, settings.model or "", item)
    metadata = {
        "provided_units_by_source": _provided_units(item),
        "allowed_tool_evidence_ids": (
            [item.tool_evidence["evidence_id"]] if item.tool_evidence else []
        ),
    }
    outcome = (
        caller(settings, request, item.prompt.output_schema, metadata)
        if caller else call_codex_cli_stage6(
            settings, request, item.prompt.output_schema,
            reasoning_effort=REASONING_EFFORT,
        )
    )
    parsed_answer = None
    structure_errors: list[str] = []
    evaluation = None
    if outcome.result.status == "success" and outcome.result.raw_response:
        parsed = parse_structured_answer_v4(
            outcome.result.raw_response,
            expected_task_id=item.task["task_id"],
            expected_answer_type=item.task["answer_type"],
            variant=item.plan.variant,
            provided_units_by_source=metadata["provided_units_by_source"],
            allowed_tool_evidence_ids=metadata["allowed_tool_evidence_ids"],
        )
        parsed_answer = parsed.answer
        structure_errors = parsed.errors
        if parsed.passed:
            grammars = load_and_validate_tasks_v4().grammars
            evaluation = evaluate_typed_answer_v4(
                item.task, parsed.answer, structure_passed=True, grammars=grammars,
            ).to_dict()
    local_record = {
        "experiment_id": experiment_id,
        "task_id": item.task["task_id"],
        "variant": item.plan.variant,
        "model": settings.model,
        "reasoning_effort": REASONING_EFFORT,
        "not_part_of_frozen_experiment": True,
        "ui_single_call": True,
        "raw_response": outcome.result.raw_response,
        "parsed_response": parsed_answer,
        "structure_errors": structure_errors,
        "evaluation": evaluation,
        "call_status": outcome.result.status,
        "token_usage": {
            "input_tokens": outcome.result.input_tokens,
            "output_tokens": outcome.result.output_tokens,
            "total_tokens": outcome.result.total_tokens,
        },
        "latency_ms": outcome.result.latency_ms,
        "error_type": outcome.result.error_type,
        "sanitized_error": outcome.result.sanitized_error,
        "telemetry": outcome.telemetry.to_dict(),
        "retrieved_source_ids": [context["source_id"] for context in item.contexts],
        "tool_evidence": item.tool_evidence,
    }
    append_run_record(experiment_log_path(experiment_id), local_record)
    return {
        "task": to_model_input_v4(item.task),
        "variant": item.plan.variant,
        "model": settings.model,
        "call_status": outcome.result.status,
        "parsed_response": parsed_answer,
        "structure_errors": structure_errors,
        "evaluation": safe_for_display(evaluation),
        "retrieval_contexts": safe_for_display(item.contexts),
        "tool_evidence": safe_for_display(item.tool_evidence),
        "token_usage": local_record["token_usage"],
        "latency_ms": outcome.result.latency_ms,
        "error_type": outcome.result.error_type,
        "sanitized_error": (
            "模型调用失败；详细脱敏诊断只保存在本地忽略日志。"
            if outcome.result.sanitized_error else None
        ),
        "local_log_saved": True,
        "call_count": 1,
        "experiment_boundary": "探索性调用，不属于或覆盖冻结的 50 项实验",
    }

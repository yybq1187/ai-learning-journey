"""阶段七单题探索性调用；与冻结 60 项完全分离。"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from llm_api import CallRequest
from settings import LLMSettings
from stage6_codex_telemetry import Stage6CodexOutcome, call_codex_cli_stage6, public_telemetry
from stage7_prompting import render_prompt_v5
from stage7_retrieval import Stage7Retriever
from structured_output_v5 import parse_structured_answer_v5
from task_data_v5 import PROJECT_ROOT, model_projection_v5


EXPLORATORY_EXPERIMENT_ID = "stage7-exploratory-v1"
EXPLORATORY_LOG = PROJECT_ROOT / "artifacts" / "runs" / f"{EXPLORATORY_EXPERIMENT_ID}.jsonl"


def prepare_exploratory(task: dict[str, Any], variant: str, retriever: Stage7Retriever) -> tuple[list[dict[str, Any]], Any]:
    contexts = [] if variant == "baseline_v5" else (retriever.bm25(task["question"]) if variant == "bm25_v5" else retriever.hybrid(task["question"]))
    return contexts, render_prompt_v5(task, variant, contexts or None)


def preview_exploratory(task: dict[str, Any], variant: str, retriever: Stage7Retriever) -> dict[str, Any]:
    """只展示模型可见字段和检索 ID，不暴露标准答案或评测契约。"""
    contexts, prompt = prepare_exploratory(task, variant, retriever)
    return {
        "experiment_scope": "exploratory_not_in_frozen_60", "model": "gpt-5.6-terra",
        "reasoning_effort": "low", "variant": variant, "task": model_projection_v5(task),
        "retrieved_source_ids": [row["source_id"] for row in contexts],
        "provided_evidence_unit_ids": [unit["evidence_unit_id"] for row in contexts for unit in row["evidence_units"]],
        "prompt_version": prompt.version, "prompt_fingerprint": prompt.fingerprint,
    }


def execute_exploratory(settings: LLMSettings, task: dict[str, Any], variant: str, retriever: Stage7Retriever,
                        *, acknowledged: bool, caller: Callable[[LLMSettings, CallRequest, dict[str, Any]], Stage6CodexOutcome] | None = None,
                        log_path: Path = EXPLORATORY_LOG) -> dict[str, Any]:
    if not acknowledged: raise ValueError("必须先确认这会发起一次真实模型调用。")
    contexts, prompt = prepare_exploratory(task, variant, retriever)
    request = CallRequest(EXPLORATORY_EXPERIMENT_ID, task["task_id"], variant, "gpt-5.6-terra",
                          prompt.version, prompt.fingerprint, prompt.system_prompt, prompt.user_prompt,
                          [row["source_id"] for row in contexts])
    call = caller or (lambda current, req, schema: call_codex_cli_stage6(current, req, schema, reasoning_effort="low"))
    outcome = call(settings, request, prompt.output_schema)
    provided = {unit["evidence_unit_id"]: unit for row in contexts for unit in row["evidence_units"]}
    parsed = None
    if outcome.result.status == "success" and outcome.result.raw_response:
        parsed = parse_structured_answer_v5(outcome.result.raw_response, task=task, variant=variant, provided_units=provided)
    private = {
        "experiment_id": EXPLORATORY_EXPERIMENT_ID, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "task_id": task["task_id"], "variant": variant, "model": "gpt-5.6-terra", "reasoning_effort": "low",
        "prompt_fingerprint": prompt.fingerprint, "retrieved_source_ids": request.allowed_source_ids,
        "raw_response": outcome.result.raw_response, "request_id": outcome.result.request_id,
        "call_status": outcome.result.status, "parsed_response": parsed.answer if parsed else None,
        "structure_errors": parsed.errors if parsed else [], "telemetry": outcome.telemetry.to_dict(),
        "input_tokens": outcome.result.input_tokens, "output_tokens": outcome.result.output_tokens,
        "total_tokens": outcome.result.total_tokens, "error_type": outcome.result.error_type,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as stream: stream.write(json.dumps(private, ensure_ascii=False) + "\n")
    return {
        "experiment_scope": "exploratory_not_in_frozen_60", "task_id": task["task_id"], "variant": variant,
        "call_status": outcome.result.status, "parsed_response": parsed.answer if parsed else None,
        "structure_errors": parsed.errors if parsed else [], "telemetry": public_telemetry(outcome.telemetry),
        "total_tokens": outcome.result.total_tokens, "error_type": outcome.result.error_type,
    }

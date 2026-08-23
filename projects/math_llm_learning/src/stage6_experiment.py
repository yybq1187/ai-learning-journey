"""阶段六冻结、dry-run、可恢复执行和脱敏报告入口。"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from controlled_math_tools import execute_tool_contract
from evaluation_v4 import evaluate_typed_answer_v4
from llm_api import CallRequest
from run_logging import append_run_record, load_run_records
from settings import LLMSettings, load_settings, require_model_setting
from stage5_evidence import retrieve_with_evidence
from stage5_retrieval import load_stage5_retrieval_components
from stage6_codex_telemetry import Stage6CodexOutcome, call_codex_cli_stage6, public_telemetry
from stage6_prompting import RenderedPromptV4, render_stage6_prompt
from stage6_workflow import Stage6PlanItem, StateTraceV4, build_stage6_plan, load_stage6_evaluation_tasks
from structured_output_v4 import parse_structured_answer_v4
from task_data_v4 import PROJECT_ROOT, load_and_validate_tasks_v4


EXPERIMENT_ID = "stage6-codex-terra-evaluator-v1"
MODEL = "gpt-5.6-terra"
REASONING_EFFORT = "low"
EXECUTION_BACKEND = "codex_cli"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "stage6_freeze_manifest.json"
DEFAULT_RUN_LOG = PROJECT_ROOT / "artifacts" / "runs" / f"{EXPERIMENT_ID}.jsonl"
OFFLINE_PLAN_JSON = PROJECT_ROOT / "reports" / "stage6_offline_plan.json"
OFFLINE_PLAN_MD = PROJECT_ROOT / "reports" / "stage6_offline_plan.md"
PUBLIC_RESULTS = PROJECT_ROOT / "reports" / "stage6_results.jsonl"
PUBLIC_SUMMARY = PROJECT_ROOT / "reports" / "stage6_summary.json"


@dataclass(frozen=True)
class PreparedStage6Item:
    plan: Stage6PlanItem
    task: dict[str, Any]
    contexts: list[dict[str, Any]]
    tool_evidence: dict[str, Any] | None
    prompt: RenderedPromptV4


Stage6Caller = Callable[[LLMSettings, CallRequest, dict[str, Any], dict[str, Any]], Stage6CodexOutcome]


def _tool_dict(evidence: Any) -> dict[str, Any]:
    return asdict(evidence)


def load_prepared_stage6_items(model: str = MODEL) -> list[PreparedStage6Item]:
    tasks = load_stage6_evaluation_tasks()
    task_by_id = {task["task_id"]: task for task in tasks}
    plan = build_stage6_plan(tasks)
    index, evidence_map = load_stage5_retrieval_components()
    prepared: list[PreparedStage6Item] = []
    for item in plan:
        task = task_by_id[item.task_id]
        contexts = [] if item.variant == "baseline_v4" else retrieve_with_evidence(index, task["question"], evidence_map, 3)
        tool_evidence: dict[str, Any] | None = None
        if item.tool_required:
            evidence = execute_tool_contract(task["tool_contract"])
            if evidence.status != "success":
                raise ValueError(f"{item.task_id}: 冻结工具准备失败，不能降级调用。")
            tool_evidence = _tool_dict(evidence)
        prompt = render_stage6_prompt(task, item.variant, contexts=contexts or None, tool_evidence=tool_evidence)
        prepared.append(PreparedStage6Item(item, task, contexts, tool_evidence, prompt))
    return prepared


def build_stage6_request(experiment_id: str, model: str, prepared: PreparedStage6Item) -> CallRequest:
    return CallRequest(
        experiment_id=experiment_id, task_id=prepared.task["task_id"],
        variant=prepared.plan.variant, model=model, prompt_version=prepared.prompt.version,
        prompt_fingerprint=prepared.prompt.fingerprint,
        system_prompt=prepared.prompt.system_prompt, user_prompt=prepared.prompt.user_prompt,
        allowed_source_ids=[context["source_id"] for context in prepared.contexts],
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _implementation_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT.parents[1], capture_output=True,
        text=True, encoding="utf-8", check=True,
    ).stdout.strip()


def freeze_paths() -> list[Path]:
    paths = [
        PROJECT_ROOT / "data" / "math_tasks_v4.jsonl",
        PROJECT_ROOT / "data" / "concept_grammars_v4.json",
        PROJECT_ROOT / "data" / "fixtures" / "evaluation_v4_regression.jsonl",
        PROJECT_ROOT / "schemas" / "math_answer_v4.schema.json",
        PROJECT_ROOT / "src" / "task_data_v4.py",
        PROJECT_ROOT / "src" / "evaluation_v4.py",
        PROJECT_ROOT / "src" / "structured_output_v4.py",
        PROJECT_ROOT / "src" / "stage6_prompting.py",
        PROJECT_ROOT / "src" / "stage6_retrieval.py",
        PROJECT_ROOT / "src" / "stage6_codex_telemetry.py",
        PROJECT_ROOT / "src" / "stage6_workflow.py",
        PROJECT_ROOT / "src" / "stage6_experiment.py",
        PROJECT_ROOT / "src" / "controlled_math_tools.py",
        PROJECT_ROOT / "data" / "corpus" / "openstax_chunks.jsonl",
        PROJECT_ROOT / "data" / "corpus" / "hefferon_chunks.jsonl",
        PROJECT_ROOT / "data" / "corpus" / "evidence_units" / "openstax_evidence_units.jsonl",
        PROJECT_ROOT / "data" / "corpus" / "evidence_units" / "hefferon_evidence_units.jsonl",
    ]
    for version in ("math_answer_v4", "math_answer_rag_v4", "math_answer_tool_v4"):
        paths.extend([
            PROJECT_ROOT / "prompts" / version / "system.txt",
            PROJECT_ROOT / "prompts" / version / "user_template.txt",
        ])
    return paths


def build_stage6_manifest(implementation_commit: str | None = None) -> dict[str, Any]:
    loaded = load_and_validate_tasks_v4()
    if loaded.errors:
        raise ValueError("任务与概念语法未通过校验。")
    prepared = load_prepared_stage6_items()
    relative_hashes = {
        path.relative_to(PROJECT_ROOT).as_posix(): _sha256(path) for path in freeze_paths()
    }
    payload: dict[str, Any] = {
        "title": "阶段六统一数学值与概念语法封存清单",
        "experiment_id": EXPERIMENT_ID,
        "implementation_commit": implementation_commit or _implementation_commit(),
        "model": MODEL, "execution_backend": EXECUTION_BACKEND,
        "reasoning_effort": REASONING_EFFORT,
        "task_count": 20, "planned_call_count": 50,
        "variant_counts": dict(Counter(item.plan.variant for item in prepared)),
        "deterministic_pair_count": 5, "concept_pair_count": 5,
        "tool_applicable_count": sum(item.plan.tool_required for item in prepared),
        "regression_case_count": 120,
        "bm25": {"k1": 1.5, "b": 0.75, "top_k": 3},
        "retry_policy": "每个计划项最多一次；任何终态恢复时跳过；不自动重试。",
        "file_sha256": relative_hashes,
        "items": [{
            "position": item.plan.position, "task_id": item.plan.task_id,
            "variant": item.plan.variant, "prompt_version": item.prompt.version,
            "prompt_fingerprint": item.prompt.fingerprint,
            "retrieved_source_ids": [context["source_id"] for context in item.contexts],
            "tool_evidence_id": item.tool_evidence.get("evidence_id") if item.tool_evidence else None,
        } for item in prepared],
    }
    payload["manifest_fingerprint"] = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return payload


def write_stage6_manifest(manifest: dict[str, Any], path: Path = DEFAULT_MANIFEST) -> None:
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def validate_stage6_manifest(path: Path = DEFAULT_MANIFEST) -> list[str]:
    if not path.is_file():
        return ["阶段六冻结 manifest 不存在。"]
    stored = json.loads(path.read_text(encoding="utf-8"))
    fingerprint = stored.pop("manifest_fingerprint", None)
    expected = hashlib.sha256(json.dumps(stored, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    errors: list[str] = []
    if fingerprint != expected:
        errors.append("manifest 自身指纹不一致。")
    for relative, digest in stored.get("file_sha256", {}).items():
        target = PROJECT_ROOT / relative
        if not target.is_file() or _sha256(target) != digest:
            errors.append(f"冻结文件哈希失效：{relative}。")
    if stored.get("planned_call_count") != 50:
        errors.append("manifest 计划调用数不是 50。")
    return errors


def dry_run_stage6(*, codex_available: bool, manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    prepared = load_prepared_stage6_items()
    manifest_errors = validate_stage6_manifest(manifest_path) if manifest_path.is_file() else ["尚未生成冻结 manifest。"]
    return {
        "mode": "dry-run，未初始化模型调用",
        "task_count": len({item.plan.task_id for item in prepared}),
        "planned_call_count": len(prepared),
        "variant_counts": dict(Counter(item.plan.variant for item in prepared)),
        "deterministic_pair_count": 5, "concept_pair_count": 5,
        "tool_applicable_count": sum(item.plan.tool_required for item in prepared),
        "model": MODEL, "reasoning_effort": REASONING_EFFORT,
        "execution_backend": EXECUTION_BACKEND, "codex_cli_available": codex_available,
        "freeze_manifest_valid": not manifest_errors, "freeze_manifest_errors": manifest_errors,
        "model_calls_initialized": False,
    }


def write_offline_plan_report(report: dict[str, Any]) -> None:
    OFFLINE_PLAN_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    variants = report["variant_counts"]
    lines = [
        "# 阶段六离线实验清单", "",
        "我已经构造并检查正式矩阵，但本报告由 dry-run 产生，没有初始化模型调用。", "",
        f"- 正式任务：{report['task_count']}；",
        f"- 计划项：{report['planned_call_count']}；",
        f"- baseline_v4：{variants.get('baseline_v4', 0)}；",
        f"- retrieval_v4：{variants.get('retrieval_v4', 0)}；",
        f"- retrieval_tool_v4：{variants.get('retrieval_tool_v4', 0)}；",
        f"- 确定性 pair：{report['deterministic_pair_count']}；",
        f"- 概念 pair：{report['concept_pair_count']}；",
        f"- 工具实验项：{report['tool_applicable_count']}；",
        f"- 模型：`{report['model']}`；",
        f"- 后端：`{report['execution_backend']}`；",
        f"- reasoning effort：`{report['reasoning_effort']}`；",
        f"- Codex CLI 可用：{report['codex_cli_available']}；",
        f"- 冻结清单有效：{report['freeze_manifest_valid']}；",
        "- 模型调用初始化：否。",
    ]
    OFFLINE_PLAN_MD.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _provided_units(prepared: PreparedStage6Item) -> dict[str, list[str]]:
    return {
        context["source_id"]: [unit["evidence_unit_id"] for unit in context["evidence_units"]]
        for context in prepared.contexts
    }


def _default_caller(settings: LLMSettings, request: CallRequest, schema: dict[str, Any], _metadata: dict[str, Any]) -> Stage6CodexOutcome:
    return call_codex_cli_stage6(settings, request, schema, reasoning_effort=REASONING_EFFORT)


def execute_stage6(
    settings: LLMSettings, *, log_path: Path = DEFAULT_RUN_LOG,
    caller: Stage6Caller = _default_caller, limit: int | None = None,
) -> list[dict[str, Any]]:
    errors = validate_stage6_manifest()
    if errors:
        raise ValueError("冻结 manifest 失效：" + "；".join(errors))
    require_model_setting(settings)
    prepared_items = load_prepared_stage6_items(settings.model or MODEL)
    existing = load_run_records(log_path)
    terminal = {(row.get("experiment_id"), row.get("task_id"), row.get("variant")) for row in existing}
    calls = 0
    consecutive_systemic = 0
    for prepared in prepared_items:
        key = (EXPERIMENT_ID, prepared.plan.task_id, prepared.plan.variant)
        if key in terminal:
            continue
        if limit is not None and calls >= limit:
            break
        trace = StateTraceV4()
        trace.transition("context_ready")
        if prepared.plan.tool_required:
            trace.transition("tool_ready")
        trace.transition("request_sent")
        request = build_stage6_request(EXPERIMENT_ID, settings.model or MODEL, prepared)
        metadata = {
            "provided_units_by_source": _provided_units(prepared),
            "allowed_tool_evidence_ids": [prepared.tool_evidence["evidence_id"]] if prepared.tool_evidence else [],
        }
        outcome = caller(settings, request, prepared.prompt.output_schema, metadata)
        calls += 1
        result = outcome.result
        record: dict[str, Any] = {
            "experiment_id": EXPERIMENT_ID, "run_id": f"{prepared.plan.position:03d}",
            "task_id": prepared.plan.task_id, "variant": prepared.plan.variant,
            "model": settings.model or MODEL, "execution_backend": EXECUTION_BACKEND,
            "reasoning_effort": REASONING_EFFORT, "prompt_version": prepared.prompt.version,
            "prompt_fingerprint": prepared.prompt.fingerprint,
            "retrieved_source_ids": [context["source_id"] for context in prepared.contexts],
            "provided_evidence_unit_ids": [unit for units in metadata["provided_units_by_source"].values() for unit in units],
            "tool_evidence": prepared.tool_evidence, "call_status": result.status,
            "raw_response": result.raw_response, "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens, "total_tokens": result.total_tokens,
            "latency_ms": result.latency_ms, "error_type": result.error_type,
            "sanitized_error": result.sanitized_error, "telemetry": outcome.telemetry.to_dict(),
        }
        if result.status == "success" and result.raw_response:
            trace.transition("response_received")
            parsed = parse_structured_answer_v4(
                result.raw_response, expected_task_id=prepared.task["task_id"],
                expected_answer_type=prepared.task["answer_type"], variant=prepared.plan.variant,
                provided_units_by_source=metadata["provided_units_by_source"],
                allowed_tool_evidence_ids=metadata["allowed_tool_evidence_ids"],
            )
            record["parsed_response"] = parsed.answer
            record["structure_errors"] = parsed.errors
            if parsed.passed:
                trace.transition("parsed")
                evaluation = evaluate_typed_answer_v4(
                    prepared.task, parsed.answer, structure_passed=True,
                    grammars=load_and_validate_tasks_v4().grammars,
                )
                trace.transition("evaluated")
                record["evaluation"] = evaluation.to_dict()
                trace.transition("logged")
            else:
                trace.transition("schema_error")
        else:
            trace.transition("empty_response" if result.status == "empty_response" else "api_error")
        record["terminal_state"] = trace.state
        append_run_record(log_path, record)
        existing.append(record)
        systemic = result.error_type in {"AuthenticationError", "ModelNotFound", "FileNotFoundError"}
        consecutive_systemic = consecutive_systemic + 1 if systemic else 0
        if consecutive_systemic >= 2:
            break
    return load_run_records(log_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="阶段六冻结实验")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    settings = load_settings()
    if args.dry_run:
        from codex_cli import discover_codex_executable
        try:
            discover_codex_executable()
            available = True
        except FileNotFoundError:
            available = False
        report = dry_run_stage6(codex_available=available)
        write_offline_plan_report(report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    execute_stage6(settings, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

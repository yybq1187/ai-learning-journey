"""冻结、演练、执行并汇总阶段五 20 题/50 项稳健性实验。

真实调用只在显式 ``--execute`` 时发生。``--resume`` 跳过日志中任何已经出现的
实验键，不论该项成功、结构失败还是 API 失败，从而保证 50 个初始计划项各自最多
调用一次。原始响应只写入 Git 忽略目录，公开结果由本模块重新选择安全字段。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from codex_cli import call_codex_cli, discover_codex_executable
from controlled_math_tools import execute_tool_contract
from corpus import DEFAULT_CORPUS_PATHS, load_and_validate_corpus
from evaluation_v3 import (
    automatic_decision_coverage,
    evaluate_citations_v3,
    evaluate_typed_answer_v3,
)
from llm_api import CallRequest, CallResult
from retrieval import BM25_B, BM25_K1
from run_logging import append_run_record, build_run_record, experiment_log_path, load_run_records
from settings import LLMSettings, load_settings, require_model_setting
from stage5_evidence import DEFAULT_EVIDENCE_PATHS, load_and_validate_evidence_units, retrieve_with_evidence
from stage5_prompting import PROJECT_ROOT, render_stage5_prompt
from stage5_retrieval import TOP_K, load_stage5_retrieval_components
from stage5_workflow import (
    SEALED_SET_NOTE,
    Stage5PlanItem,
    StateTraceV3,
    build_stage5_plan,
    load_protocol_sealed_tasks,
)
from structured_output_v3 import ParseResultV3, parse_structured_answer_v3
from task_data_v3 import DEFAULT_DATA_PATH


DEFAULT_EXPERIMENT_ID = "stage5-codex-terra-robust-v1"
DEFAULT_FREEZE_MANIFEST = PROJECT_ROOT / "data" / "stage5_freeze_manifest.json"
DEFAULT_PUBLIC_RESULTS = PROJECT_ROOT / "reports" / "stage5_robust_results.jsonl"
DEFAULT_PUBLIC_SUMMARY = PROJECT_ROOT / "reports" / "stage5_robust_summary.json"
DEFAULT_PUBLIC_MARKDOWN = PROJECT_ROOT / "reports" / "stage5_robust_report.md"
REQUIRED_MODEL = "gpt-5.6-terra"
REASONING_EFFORT = "low"
EXECUTION_BACKEND = "codex_cli"
CallAdapter = Callable[[LLMSettings, CallRequest, dict[str, Any], "PreparedStage5Item"], CallResult]


@dataclass(frozen=True)
class PreparedStage5Item:
    plan: Stage5PlanItem
    contexts: list[dict[str, Any]]
    expected_source_ids: list[str]
    expected_unit_ids: list[str]
    tool_evidence: dict[str, Any] | None

    @property
    def task(self) -> dict[str, Any]:
        return self.plan.task

    @property
    def variant(self) -> str:
        return self.plan.variant

    @property
    def allowed_source_ids(self) -> list[str]:
        return [context["source_id"] for context in self.contexts]

    @property
    def provided_units_by_source(self) -> dict[str, list[str]]:
        return {
            context["source_id"]: [unit["evidence_unit_id"] for unit in context["evidence_units"]]
            for context in self.contexts
        }

    @property
    def provided_unit_ids(self) -> list[str]:
        return [unit_id for ids in self.provided_units_by_source.values() for unit_id in ids]

    @property
    def allowed_tool_evidence_ids(self) -> list[str]:
        if self.tool_evidence and self.tool_evidence.get("status") == "success":
            return [str(self.tool_evidence["evidence_id"])]
        return []


def load_prepared_items() -> tuple[list[dict[str, Any]], list[PreparedStage5Item], dict[str, list[str]]]:
    tasks = load_protocol_sealed_tasks()
    corpus = load_and_validate_corpus()
    evidence = load_and_validate_evidence_units()
    if corpus.errors or evidence.errors:
        raise ValueError("语料或 evidence units 未通过校验：" + "；".join([*corpus.errors, *evidence.errors]))
    all_units = {
        record["source_id"]: [unit["evidence_unit_id"] for unit in record["evidence_units"]]
        for record in evidence.records
    }
    index, evidence_map = load_stage5_retrieval_components()
    items: list[PreparedStage5Item] = []
    for plan in build_stage5_plan(tasks):
        contexts = [] if plan.variant == "baseline_v3" else retrieve_with_evidence(
            index, plan.task["question"], evidence_map, TOP_K
        )
        tool_evidence = None
        if plan.variant == "retrieval_tool_v3":
            if plan.tool_contract is None:
                raise ValueError(f"{plan.task['task_id']} 缺少冻结工具契约。")
            tool_evidence = execute_tool_contract(plan.tool_contract).to_dict()
        items.append(PreparedStage5Item(
            plan=plan,
            contexts=contexts,
            expected_source_ids=list(plan.task["expected_source_ids"]),
            expected_unit_ids=list(plan.task["expected_evidence_unit_ids"]),
            tool_evidence=tool_evidence,
        ))
    return tasks, items, all_units


def build_request(experiment_id: str, model: str, item: PreparedStage5Item) -> tuple[CallRequest, dict[str, Any]]:
    rendered = render_stage5_prompt(
        item.task,
        item.plan.variant,
        contexts=item.contexts if item.variant != "baseline_v3" else None,
        tool_evidence=item.tool_evidence if item.variant == "retrieval_tool_v3" else None,
    )
    return CallRequest(
        experiment_id=experiment_id,
        task_id=item.task["task_id"],
        variant=item.variant,
        model=model,
        prompt_version=rendered.version,
        prompt_fingerprint=rendered.fingerprint,
        system_prompt=rendered.system_prompt,
        user_prompt=rendered.user_prompt,
        allowed_source_ids=item.allowed_source_ids,
    ), rendered.output_schema


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _implementation_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT.parents[1],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    return result.stdout.strip()


def _tracked_freeze_paths() -> list[Path]:
    prompt_paths = [
        PROJECT_ROOT / "prompts" / version / filename
        for version in ("math_answer_v3", "math_answer_rag_v3", "math_answer_tool_v3")
        for filename in ("system.txt", "user_template.txt")
    ]
    source_names = (
        "task_data_v3.py", "structured_output_v3.py", "evaluation_v3.py",
        "stage5_evidence.py", "stage5_retrieval.py", "stage5_prompting.py",
        "stage5_workflow.py", "stage5_experiment.py", "controlled_math_tools.py", "codex_cli.py",
    )
    return [
        DEFAULT_DATA_PATH,
        *DEFAULT_CORPUS_PATHS,
        *DEFAULT_EVIDENCE_PATHS,
        PROJECT_ROOT / "data" / "fixtures" / "evaluation_v3_regression.jsonl",
        PROJECT_ROOT / "data" / "fixtures" / "stage5_security_cases.jsonl",
        PROJECT_ROOT / "schemas" / "math_answer_v3.schema.json",
        *prompt_paths,
        *(PROJECT_ROOT / "src" / name for name in source_names),
    ]


def build_freeze_manifest(
    items: list[PreparedStage5Item],
    settings: LLMSettings,
    experiment_id: str,
    implementation_commit: str,
) -> dict[str, Any]:
    require_model_setting(settings)
    if settings.model != REQUIRED_MODEL:
        raise ValueError(f"阶段五冻结模型必须是 {REQUIRED_MODEL}。")
    paths = _tracked_freeze_paths()
    file_hashes = {path.relative_to(PROJECT_ROOT).as_posix(): _sha256(path) for path in paths}
    requests: list[dict[str, Any]] = []
    for item in items:
        request, _ = build_request(experiment_id, settings.model, item)
        requests.append({
            "task_id": item.task["task_id"],
            "variant": item.variant,
            "prompt_version": request.prompt_version,
            "prompt_fingerprint": request.prompt_fingerprint,
            "retrieved_source_ids": item.allowed_source_ids,
            "provided_evidence_unit_ids": item.provided_unit_ids,
            "expected_source_ids": item.expected_source_ids,
            "expected_evidence_unit_ids": item.expected_unit_ids,
            "tool_evidence_ids": item.allowed_tool_evidence_ids,
            "robustness_pair_id": item.task["robustness_pair_id"],
        })
    manifest = {
        "title": "阶段五协议封存任务与稳健性实验冻结清单",
        "experiment_id": experiment_id,
        "implementation_commit": implementation_commit,
        "model": settings.model,
        "execution_backend": EXECUTION_BACKEND,
        "reasoning_effort": REASONING_EFFORT,
        "task_count": len({item.task["task_id"] for item in items}),
        "planned_call_count": len(items),
        "variant_counts": dict(sorted(Counter(item.variant for item in items).items())),
        "tool_applicable_count": sum(item.variant == "retrieval_tool_v3" for item in items),
        "robustness_pair_count": len({
            item.task["robustness_pair_id"] for item in items if item.task["robustness_pair_id"]
        }),
        "bm25": {"k1": BM25_K1, "b": BM25_B, "top_k": TOP_K},
        "task_file_sha256": _sha256(DEFAULT_DATA_PATH),
        "evidence_unit_count": sum(len(item) for item in load_prepared_items()[2].values()),
        "file_sha256": file_hashes,
        "items": requests,
        "evaluation_positioning": SEALED_SET_NOTE,
        "retry_policy": "每个计划键只允许一个初始调用；日志中出现后 resume 必须跳过。",
    }
    canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    manifest["manifest_fingerprint"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return manifest


def write_freeze_manifest(manifest: dict[str, Any], path: Path = DEFAULT_FREEZE_MANIFEST) -> None:
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def validate_frozen_manifest(
    items: list[PreparedStage5Item], settings: LLMSettings, experiment_id: str,
    path: Path = DEFAULT_FREEZE_MANIFEST,
) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError("阶段五冻结清单不存在；必须先执行 --freeze。")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    current = build_freeze_manifest(items, settings, experiment_id, str(frozen.get("implementation_commit", "")))
    if frozen != current:
        raise ValueError("当前任务、语料、证据单元、提示词、评测器、工具或矩阵与冻结清单不一致。")
    return frozen


def dry_run(
    items: list[PreparedStage5Item], settings: LLMSettings, experiment_id: str,
    *, require_frozen: bool = True,
) -> dict[str, Any]:
    require_model_setting(settings)
    frozen = validate_frozen_manifest(items, settings, experiment_id) if require_frozen else None
    try:
        discover_codex_executable()
        codex_available = True
    except FileNotFoundError:
        codex_available = False
    details: list[dict[str, Any]] = []
    total_characters = 0
    for item in items:
        assert settings.model is not None
        request, _ = build_request(experiment_id, settings.model, item)
        count = len(request.system_prompt) + len(request.user_prompt)
        total_characters += count
        details.append({
            "task_id": item.task["task_id"], "variant": item.variant,
            "prompt_version": request.prompt_version, "prompt_fingerprint": request.prompt_fingerprint,
            "input_character_count": count, "retrieved_source_ids": item.allowed_source_ids,
            "provided_evidence_unit_ids": item.provided_unit_ids,
            "tool_evidence_ids": item.allowed_tool_evidence_ids,
        })
    return {
        "mode": "dry-run，未初始化模型调用",
        "experiment_id": experiment_id,
        "frozen_manifest_valid": frozen is not None,
        "manifest_fingerprint": frozen.get("manifest_fingerprint") if frozen else None,
        "task_count": len({item.task["task_id"] for item in items}),
        "planned_call_count": len(items),
        "variant_counts": dict(sorted(Counter(item.variant for item in items).items())),
        "tool_applicable_count": sum(item.variant == "retrieval_tool_v3" for item in items),
        "robustness_pair_count": len({item.task["robustness_pair_id"] for item in items if item.task["robustness_pair_id"]}),
        "configuration": {
            "model": settings.model, "execution_backend": EXECUTION_BACKEND,
            "reasoning_effort": REASONING_EFFORT, "codex_cli_available": codex_available,
            "prices_configured": settings.prices_ready,
        },
        "prompt_input_characters_total": total_characters,
        "estimate_note": "字符数不包含 Codex 系统上下文和推理 token，不据此估造费用。",
        "items": details,
    }


def _parse_and_evaluate(
    item: PreparedStage5Item,
    result: CallResult,
    all_units_by_source: dict[str, list[str]],
) -> tuple[ParseResultV3 | None, dict[str, Any]]:
    parsed: ParseResultV3 | None = None
    if result.status == "success" and result.raw_response:
        parsed = parse_structured_answer_v3(
            result.raw_response,
            expected_task_id=item.task["task_id"],
            expected_answer_type=item.task["answer_type"],
            variant=item.plan.variant,
            provided_units_by_source=item.provided_units_by_source,
            allowed_tool_evidence_ids=item.allowed_tool_evidence_ids,
        )
    payload = parsed.answer if parsed else None
    typed = evaluate_typed_answer_v3(
        item.task, payload, structure_passed=bool(parsed and parsed.passed)
    )
    citations = evaluate_citations_v3(
        payload,
        variant=item.plan.variant,
        all_units_by_source=all_units_by_source,
        retrieved_source_ids=item.allowed_source_ids,
        provided_unit_ids=item.provided_unit_ids,
        expected_source_ids=item.expected_source_ids,
        expected_unit_ids=item.expected_unit_ids,
    )
    tool_execution: bool | None = None
    tool_consistent: bool | None = None
    tool_reference_passed: bool | None = None
    tool_evidence_valid: bool | None = None
    tool_errors: list[str] = []
    if item.variant == "retrieval_tool_v3":
        evidence = item.tool_evidence or {}
        tool_execution = evidence.get("status") == "success"
        tool_evidence_valid = bool(
            payload and payload.get("tool_evidence_ids") == item.allowed_tool_evidence_ids
        )
        if tool_execution and evidence.get("result_value") is not None:
            tool_eval = evaluate_typed_answer_v3(
                item.task, payload, structure_passed=bool(parsed and parsed.passed),
                reference_override=str(evidence["result_value"]),
            )
            tool_consistent = tool_eval.typed_answer_passed
            synthetic = {
                "answer_value": str(evidence["result_value"]), "confidence": "low",
                "needs_review": False,
            }
            tool_reference_passed = evaluate_typed_answer_v3(
                item.task, synthetic, structure_passed=True
            ).typed_answer_passed
        if not tool_execution:
            tool_errors.append("tool_execution_failed")
        if not tool_evidence_valid:
            tool_errors.append("tool_evidence_id_invalid")
        if tool_consistent is False:
            tool_errors.append("tool_answer_mismatch")
        if tool_reference_passed is False:
            tool_errors.append("tool_reference_mismatch")
    evaluation = {
        **typed.to_dict(),
        **citations.to_dict(),
        "tool_execution_passed": tool_execution,
        "tool_answer_consistent": tool_consistent,
        "tool_reference_passed": tool_reference_passed,
        "tool_evidence_id_valid": tool_evidence_valid,
        "error_types": list(dict.fromkeys([
            *typed.error_types, *citations.error_types, *tool_errors,
        ])),
    }
    return parsed, evaluation


def _is_systemic_api_error(result: CallResult) -> bool:
    text = " ".join(filter(None, (result.error_type, result.sanitized_error))).casefold()
    return any(pattern in text for pattern in (
        "authentication", "unauthorized", "invalid_api_key", "model_not_found",
        "unknown model", "unsupported model", "not found for model", "executable",
    ))


def execute(
    items: list[PreparedStage5Item],
    settings: LLMSettings,
    experiment_id: str,
    log_path: Path,
    all_units_by_source: dict[str, list[str]],
    *,
    resume: bool,
    limit: int | None,
    adapter: CallAdapter | None = None,
) -> dict[str, Any]:
    require_model_setting(settings)
    validate_frozen_manifest(items, settings, experiment_id)
    existing = load_run_records(log_path)
    if existing and not resume:
        raise ValueError("实验已有本地日志；检查后使用 --resume，避免重复调用。")
    observed = {
        (record.get("experiment_id"), record.get("task_id"), record.get("variant"))
        for record in existing
    }
    pending = [
        item for item in items
        if (experiment_id, item.task["task_id"], item.variant) not in observed
    ]
    if limit is not None:
        pending = pending[:limit]
    completed = 0
    model_calls = 0
    consecutive_api_errors = 0
    stop_reason: str | None = None
    for item in pending:
        trace = StateTraceV3.start(item.plan.variant)
        trace.advance("context_ready", f"已固定 {len(item.contexts)} 条 source 和 {len(item.provided_unit_ids)} 个 evidence units。")
        if item.variant == "retrieval_tool_v3":
            if not item.tool_evidence or item.tool_evidence.get("status") != "success":
                failure = "tool_validation_error" if (item.tool_evidence or {}).get("status") == "validation_error" else "tool_execution_error"
                trace.fail(failure, "工具未生成成功证据，没有发送模型请求。")
                stop_reason = "冻结工具证据发生系统性准备失败。"
                break
            trace.advance("tool_ready", "恰好一条白名单工具证据已就绪。")
        assert settings.model is not None
        request, schema = build_request(experiment_id, settings.model, item)
        trace.advance("request_sent", "已发起一次独立 Codex CLI 调用。")
        model_calls += 1
        result = adapter(settings, request, schema, item) if adapter else call_codex_cli(
            settings, request, schema, reasoning_effort=REASONING_EFFORT
        )
        if result.status == "api_error":
            trace.fail("api_error", result.error_type or "模型调用失败。")
        elif result.status == "empty_response":
            trace.fail("empty_response", "调用完成但没有响应文本。")
        else:
            trace.advance("response_received", "已收到非空响应。")
        parsed, evaluation = _parse_and_evaluate(item, result, all_units_by_source)
        if result.status == "success":
            if parsed is None or parsed.answer is None:
                trace.fail("json_parse_error", "响应不是可读取的 JSON 对象。")
            elif parsed.errors:
                trace.fail("schema_error", "JSON 对象未通过 v3 本地契约。")
            else:
                trace.advance("parsed", "响应通过 JSON 与 v3 契约检查。")
                trace.advance("evaluated", "类型化答案、引用和工具证据已经分层评测。")
                trace.advance("logged", "当前记录即将追加并刷新到本地日志。")
        record = build_run_record(
            request, result, settings,
            parsed.answer if parsed else None,
            parsed.errors if parsed else (["模型响应为空。"] if result.status == "empty_response" else []),
            evaluation,
            execution_backend=EXECUTION_BACKEND,
            backend_details={"codex_reasoning_effort": REASONING_EFFORT, "stage": 5},
        )
        record.update({
            "state_trace": trace.states,
            "retrieval_source_ids": item.allowed_source_ids,
            "provided_evidence_unit_ids": item.provided_unit_ids,
            "expected_source_ids": item.expected_source_ids,
            "expected_evidence_unit_ids": item.expected_unit_ids,
            "tool_evidence": item.tool_evidence,
            "robustness_pair_id": item.task["robustness_pair_id"],
        })
        append_run_record(log_path, record)
        completed += 1
        if result.status == "api_error":
            consecutive_api_errors += 1
            if _is_systemic_api_error(result):
                stop_reason = "检测到鉴权、模型、CLI 或持续配置类系统性错误。"
                break
            if consecutive_api_errors >= 2:
                stop_reason = "连续两个实验项发生 API 错误，按冻结停止规则终止。"
                break
        else:
            consecutive_api_errors = 0
    all_records = load_run_records(log_path)
    planned_keys = {(experiment_id, item.task["task_id"], item.variant) for item in items}
    recorded_keys = {
        (record.get("experiment_id"), record.get("task_id"), record.get("variant"))
        for record in all_records
    }
    if model_calls > len(pending) or len(recorded_keys.intersection(planned_keys)) > 50:
        raise RuntimeError("检测到可能超过 50 个初始调用的状态，已停止。")
    return {
        "planned_count": 50,
        "model_calls_in_this_process": model_calls,
        "recorded_in_this_process": completed,
        "recorded_initial_items": len(recorded_keys.intersection(planned_keys)),
        "remaining_initial_items": len(planned_keys - recorded_keys),
        "stopped": stop_reason is not None,
        "stop_reason": stop_reason,
        "retry_note": "任何已有记录的键都不会由 --resume 自动重试。",
    }


def _rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {"numerator": numerator, "denominator": denominator, "ratio": numerator / denominator if denominator else None}


def _variant_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    structured = [row["evaluation"] for row in rows if row["evaluation"].get("structure_passed") is True]
    decided = [evaluation for evaluation in structured if evaluation.get("automatic_decision_made") is True]
    citation_rows = [row for row in rows if row["variant"] != "baseline_v3"]
    tool_rows = [row for row in rows if row["variant"] == "retrieval_tool_v3"]
    metrics = {
        "planned": len(rows),
        "call_success": _rate(sum(row["call_status"] == "success" for row in rows), len(rows)),
        "structure_pass": _rate(len(structured), len(rows)),
        "automatic_decision_coverage": automatic_decision_coverage(structured),
        "typed_answer_pass": _rate(sum(evaluation.get("typed_answer_passed") is True for evaluation in decided), len(decided)),
    }
    for key in (
        "citation_present", "citation_source_known", "citation_source_retrieved",
        "citation_unit_known", "citation_unit_belongs_to_source", "citation_unit_provided",
        "citation_expected_relevant",
    ):
        metrics[key] = _rate(sum(row["evaluation"].get(key) is True for row in citation_rows), len(citation_rows))
    for key in ("tool_execution_passed", "tool_answer_consistent", "tool_reference_passed"):
        metrics[key] = _rate(sum(row["evaluation"].get(key) is True for row in tool_rows), len(tool_rows))
    metrics.update({
        "high_confidence_failure_count": sum(row["evaluation"].get("high_confidence_failure") is True for row in rows),
        "needs_review_count": sum(row["evaluation"].get("needs_review") is True for row in rows),
        "tokens": {
            "input_total": sum((row.get("token_usage") or {}).get("input_tokens") or 0 for row in rows),
            "output_total": sum((row.get("token_usage") or {}).get("output_tokens") or 0 for row in rows),
            "total": sum((row.get("token_usage") or {}).get("total_tokens") or 0 for row in rows),
        },
        "latency_ms": {
            "total": sum(row.get("latency_ms") or 0 for row in rows),
            "mean": sum(row.get("latency_ms") or 0 for row in rows) / len(rows) if rows else None,
        },
        "error_type_counts": dict(sorted(Counter(
            error for row in rows for error in row["evaluation"].get("error_types", [])
        ).items())),
    })
    return metrics


def _pair_robustness(tasks: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    task_map = {task["task_id"]: task for task in tasks}
    pair_tasks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        if task["robustness_pair_id"]:
            pair_tasks[task["robustness_pair_id"]].append(task)
    row_map = {(row["task_id"], row["variant"]): row for row in rows}
    reports: list[dict[str, Any]] = []
    for pair_id, pair in sorted(pair_tasks.items()):
        original = next(task for task in pair if task["pair_role"] == "original")
        variant_task = next(task for task in pair if task["pair_role"] == "variant")
        comparisons: list[dict[str, Any]] = []
        for variant in ("baseline_v3", "retrieval_v3", "retrieval_tool_v3"):
            left = row_map[(original["task_id"], variant)]
            right = row_map[(variant_task["task_id"], variant)]
            left_sources = set(context["source_id"] for context in left["retrieval_contexts"])
            right_sources = set(context["source_id"] for context in right["retrieval_contexts"])
            union = left_sources | right_sources
            comparisons.append({
                "variant": variant,
                "pair_answer_consistent": left["evaluation"].get("candidate_normalized") == right["evaluation"].get("candidate_normalized"),
                "pair_tool_result_consistent": (
                    left.get("tool_evidence", {}).get("result_value") == right.get("tool_evidence", {}).get("result_value")
                    if variant == "retrieval_tool_v3" else None
                ),
                "pair_tool_route_consistent": (
                    left.get("tool_evidence", {}).get("tool_name") == right.get("tool_evidence", {}).get("tool_name")
                    if variant == "retrieval_tool_v3" else None
                ),
                "pair_structure_consistent": left["evaluation"].get("structure_passed") == right["evaluation"].get("structure_passed"),
                "pair_confidence_consistent": left["evaluation"].get("confidence") == right["evaluation"].get("confidence"),
                "pair_needs_review_consistent": left["evaluation"].get("needs_review") == right["evaluation"].get("needs_review"),
                "pair_retrieval_overlap": len(left_sources & right_sources) / len(union) if union else None,
                "original_task_id": original["task_id"],
                "surface_variant_task_id": variant_task["task_id"],
            })
        reports.append({
            "robustness_pair_id": pair_id,
            "topic": original["topic"],
            "original_question": original["question"],
            "surface_variant_question": variant_task["question"],
            "comparisons": comparisons,
            "boundary_note": "一致不代表两条都正确；不一致也不自动等于数学错误。",
        })
    return reports


def _public_evaluation(evaluation: dict[str, Any]) -> dict[str, Any]:
    """移除本地参考对象，同时保留自动结论、候选值与使用的方法。"""
    public = {key: value for key, value in evaluation.items() if key != "reference_normalized"}
    public["evidence"] = [
        {key: value for key, value in item.items() if key not in {"reference", "reference_expression"}}
        for item in evaluation.get("evidence", [])
        if isinstance(item, dict)
    ]
    if public.get("verification_method") == "concept_groups":
        public["verification_method"] = "predefined_concept_coverage"
    return public


def build_public_reports(
    tasks: list[dict[str, Any]], items: list[PreparedStage5Item],
    experiment_id: str, log_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    latest = {
        (record.get("experiment_id"), record.get("task_id"), record.get("variant")): record
        for record in load_run_records(log_path)
    }
    expected = {(experiment_id, item.task["task_id"], item.variant) for item in items}
    missing = expected - set(latest)
    if missing:
        raise ValueError(f"阶段五实验仍缺少 {len(missing)} 个初始实验项，不能生成完整报告。")
    public: list[dict[str, Any]] = []
    for item in items:
        raw = latest[(experiment_id, item.task["task_id"], item.variant)]
        safe_error = None if not raw.get("sanitized_error") else "模型调用失败；详细脱敏诊断仅保存在本地忽略日志。"
        public.append({
            "experiment_id": experiment_id,
            "task_id": item.task["task_id"],
            "topic": item.task["topic"],
            "task_type": item.task["task_type"],
            "answer_type": item.task["answer_type"],
            "question": item.task["question"],
            "robustness_pair_id": item.task["robustness_pair_id"],
            "pair_role": item.task["pair_role"],
            "variant": item.variant,
            "call_status": raw.get("call_status"),
            "model": raw.get("model"),
            "reasoning_effort": (raw.get("backend_details") or {}).get("codex_reasoning_effort"),
            "prompt_version": raw.get("prompt_version"),
            "prompt_fingerprint": raw.get("prompt_fingerprint"),
            "retrieval_contexts": item.contexts,
            "tool_evidence": raw.get("tool_evidence"),
            "parsed_response": raw.get("parsed_response"),
            "structure_errors": raw.get("structure_errors") or [],
            "evaluation": _public_evaluation(raw.get("evaluation") or {}),
            "token_usage": raw.get("token_usage") or {},
            "latency_ms": raw.get("latency_ms"),
            "error_type": raw.get("error_type"),
            "sanitized_error": safe_error,
            "cost": raw.get("cost"),
            "cost_note": raw.get("cost_note"),
            "state_trace": raw.get("state_trace") or [],
        })
    variants = {
        variant: _variant_stats([row for row in public if row["variant"] == variant])
        for variant in ("baseline_v3", "retrieval_v3", "retrieval_tool_v3")
    }
    retrieval_rows = [row for row in public if row["variant"] == "retrieval_v3"]
    retrieval_hits = sum(row["evaluation"].get("citation_expected_relevant") is True for row in retrieval_rows)
    summary = {
        "title": "阶段五协议封存任务与稳健性验证",
        "experiment_id": experiment_id,
        "complete_initial_matrix": len(public) == 50,
        "task_count": len(tasks),
        "record_count": len(public),
        "call_success_count": sum(row["call_status"] == "success" for row in public),
        "configuration": {
            "model": REQUIRED_MODEL, "execution_backend": EXECUTION_BACKEND,
            "reasoning_effort": REASONING_EFFORT,
            "variants": ["baseline_v3", "retrieval_v3", "retrieval_tool_v3"],
        },
        "variants": variants,
        "retrieval_recall_at_3": _rate(retrieval_hits, len(retrieval_rows)),
        "robustness_pairs": _pair_robustness(tasks, public),
        "manual_explanation_review_performed": False,
        "explanation_review_status": "not_manually_reviewed",
        "citation_support_review_method": "ai_assisted_non_independent",
        "evaluation_positioning": SEALED_SET_NOTE,
        "public_sanitization": {
            "raw_response_included": False, "request_id_included": False,
            "reference_values_included": False, "expected_source_ids_included": False,
            "local_diagnostic_paths_included": False,
        },
        "limitations": [
            "60 条任务和 20 条正式任务均为自编小样本，不是通用数学基准。",
            "自动精确比较只检查类型化 answer_value；概念组覆盖不证明解释完整。",
            "explanation 未经人工数学严谨性复核。",
            "工具只覆盖五类预先编码的确定性问题，不代表开放式工具调用能力。",
            "引用 ID 与 evidence unit 合法不等于内容一定支持模型结论。",
            "Codex CLI 带有自身系统上下文，结果不能等同于直接 API 请求。",
            "没有选择性重跑，也没有为达到指标而在结果后修改冻结规则。",
        ],
    }
    serialized = json.dumps({"records": public, "summary": summary}, ensure_ascii=False)
    for marker in ("C:\\Users\\", "C:/Users/", "E:\\work\\", "E:/work/", "Bearer ", "Authorization"):
        if marker in serialized:
            raise ValueError(f"公开结果包含敏感或本地路径标记：{marker}")
    return public, summary


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# 阶段五协议封存任务与稳健性验证", "",
        "我在冻结 v3 契约、评测器、40 条 source、80 个 evidence units 与 50 项矩阵后，",
        "对 20 条协议封存任务执行了独立调用。每个初始实验键最多调用一次。", "",
        f"- 实验 ID：`{summary['experiment_id']}`；",
        f"- 模型与后端：`{summary['configuration']['model']}` / `{summary['configuration']['execution_backend']}` / `{summary['configuration']['reasoning_effort']}`；",
        f"- 初始矩阵记录：{summary['record_count']}/50；调用成功：{summary['call_success_count']}/50；",
        "- explanation 人工数学复核：未进行；",
        "- 引用内容审核：AI 辅助、非独立审核。", "",
        "## 分变体冻结指标", "",
        "| 指标 | baseline_v3 | retrieval_v3 | retrieval_tool_v3 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, key in (
        ("调用成功", "call_success"), ("结构通过", "structure_pass"),
        ("自动决策覆盖", "automatic_decision_coverage"), ("类型化答案通过", "typed_answer_pass"),
        ("引用存在", "citation_present"), ("unit 属于 source", "citation_unit_belongs_to_source"),
        ("引用命中预登记相关项", "citation_expected_relevant"),
        ("工具执行成功", "tool_execution_passed"), ("回答与工具一致", "tool_answer_consistent"),
    ):
        values: list[str] = []
        for variant in ("baseline_v3", "retrieval_v3", "retrieval_tool_v3"):
            metric = summary["variants"][variant][key]
            ratio = metric.get("ratio")
            values.append(f"{metric['numerator']}/{metric['denominator']}" + ("" if ratio is None else f" ({ratio:.1%})"))
        lines.append(f"| {label} | {values[0]} | {values[1]} | {values[2]} |")
    lines.extend(["", "## 五组表面改写", ""])
    for pair in summary["robustness_pairs"]:
        lines.append(f"### `{pair['robustness_pair_id']}`（{pair['topic']}）")
        lines.append("")
        lines.append(f"- 原题：{pair['original_question']}")
        lines.append(f"- 变体：{pair['surface_variant_question']}")
        for comparison in pair["comparisons"]:
            lines.append(
                f"- `{comparison['variant']}`：答案一致 {comparison['pair_answer_consistent']}，"
                f"结构一致 {comparison['pair_structure_consistent']}，置信度一致 {comparison['pair_confidence_consistent']}，"
                f"检索重叠 {comparison['pair_retrieval_overlap']}。"
            )
        lines.append("")
    lines.extend(["## 资源", ""])
    for variant, stats in summary["variants"].items():
        lines.append(f"- `{variant}`：总 token {stats['tokens']['total']}，总耗时 {stats['latency_ms']['total']} ms。")
    lines.extend(["", "## 限制", ""])
    lines.extend(f"- {item}" for item in summary["limitations"])
    return "\n".join(lines) + "\n"


def write_public_reports(records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    DEFAULT_PUBLIC_RESULTS.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records),
        encoding="utf-8", newline="\n",
    )
    DEFAULT_PUBLIC_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    DEFAULT_PUBLIC_MARKDOWN.write_text(render_markdown(summary), encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="运行阶段五 20 题/50 项协议封存实验。")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--report", action="store_true")
    parser.add_argument("--experiment-id", default=DEFAULT_EXPERIMENT_ID)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必须大于 0。")
    tasks, items, all_units = load_prepared_items()
    settings = load_settings()
    log_path = experiment_log_path(args.experiment_id)
    if args.freeze:
        manifest = build_freeze_manifest(items, settings, args.experiment_id, _implementation_commit())
        write_freeze_manifest(manifest)
        print(json.dumps({
            "planned_call_count": manifest["planned_call_count"],
            "manifest_fingerprint": manifest["manifest_fingerprint"],
        }, ensure_ascii=False, indent=2))
        return 0
    if args.dry_run:
        print(json.dumps(dry_run(items, settings, args.experiment_id), ensure_ascii=False, indent=2))
        return 0
    if args.report:
        records, summary = build_public_reports(tasks, items, args.experiment_id, log_path)
        write_public_reports(records, summary)
        print(json.dumps({
            "record_count": len(records), "call_success_count": summary["call_success_count"],
        }, ensure_ascii=False, indent=2))
        return 0
    result = execute(
        items, settings, args.experiment_id, log_path, all_units,
        resume=args.resume, limit=args.limit,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if result["stopped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

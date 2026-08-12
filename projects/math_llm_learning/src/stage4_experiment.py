"""冻结、演练、执行并汇总阶段四 15 题/35 项固定评测实验。

真实调用仍由 Codex CLI 完成，程序只在显式 ``--execute`` 时发送请求。``--resume``
跳过任何已经记录的实验键，包括 API 失败和结构失败，保证每个初始实验项最多调用
一次；需要补调时必须使用新的实验 ID 并重新获得授权。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from codex_cli import call_codex_cli, discover_codex_executable
from controlled_math_tools import execute_tool_contract
from corpus import DEFAULT_CORPUS_PATHS, load_and_validate_corpus
from llm_api import CallRequest, CallResult
from retrieval import BM25_B, BM25_K1, BM25Index
from run_logging import append_run_record, build_run_record, experiment_log_path, load_run_records
from settings import LLMSettings, load_settings, require_model_setting
from stage4_evaluation import evaluate_stage4_payload
from stage4_prompting import PROJECT_ROOT, render_stage4_prompt
from stage4_retrieval import DEFAULT_EXPECTATIONS_PATH, load_stage4_expectations
from stage4_workflow import (
    DEFAULT_TOOL_CONTRACTS_PATH,
    FIXED_EVALUATION_NOTE,
    StateTrace,
    Stage4PlanItem,
    build_stage4_plan,
    load_and_validate_tool_contracts,
    load_fixed_evaluation_tasks,
)
from structured_output_v2 import ParseResultV2, parse_structured_answer_v2


DEFAULT_EXPERIMENT_ID = "stage4-codex-terra-fixed-v1"
DEFAULT_FREEZE_MANIFEST = PROJECT_ROOT / "data" / "stage4_freeze_manifest.json"
DEFAULT_PUBLIC_RESULTS = PROJECT_ROOT / "reports" / "stage4_fixed_results.jsonl"
DEFAULT_PUBLIC_SUMMARY = PROJECT_ROOT / "reports" / "stage4_fixed_summary.json"
DEFAULT_PUBLIC_MARKDOWN = PROJECT_ROOT / "reports" / "stage4_fixed_report.md"
REQUIRED_MODEL = "gpt-5.6-terra"
REASONING_EFFORT = "low"
CallAdapter = Callable[[LLMSettings, CallRequest, dict[str, Any], "PreparedStage4Item"], CallResult]


@dataclass(frozen=True)
class PreparedStage4Item:
    """保存已经确定的检索上下文、预期来源和可选工具证据。"""

    plan: Stage4PlanItem
    contexts: list[dict[str, Any]]
    expected_source_ids: list[str]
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
    def allowed_tool_evidence_ids(self) -> list[str]:
        if self.tool_evidence and self.tool_evidence.get("status") == "success":
            return [str(self.tool_evidence["evidence_id"])]
        return []


def load_prepared_items() -> tuple[list[dict[str, Any]], list[PreparedStage4Item], set[str]]:
    """一次性建立 35 项计划，避免执行过程中改变检索或工具路由。"""
    tasks = load_fixed_evaluation_tasks()
    contracts = load_and_validate_tool_contracts(tasks)
    expectations = load_stage4_expectations()["fixed_evaluation"]
    corpus = load_and_validate_corpus()
    if corpus.errors:
        raise ValueError("语料未通过校验：" + "；".join(corpus.errors))
    known_source_ids = {record["source_id"] for record in corpus.records}
    index = BM25Index(corpus.records, k1=BM25_K1, b=BM25_B)
    items: list[PreparedStage4Item] = []
    for plan in build_stage4_plan(tasks, contracts):
        contexts = [] if plan.variant == "baseline_v2" else [
            result.to_public_dict() for result in index.search(plan.task["question"], 3)
        ]
        evidence = (
            execute_tool_contract(plan.tool_contract).to_dict()
            if plan.tool_contract is not None else None
        )
        items.append(PreparedStage4Item(
            plan=plan,
            contexts=contexts,
            expected_source_ids=expectations[plan.task["id"]],
            tool_evidence=evidence,
        ))
    return tasks, items, known_source_ids


def build_request(
    experiment_id: str,
    model: str,
    item: PreparedStage4Item,
) -> tuple[CallRequest, dict[str, Any]]:
    """构造一次独立请求；评测答案与预期来源不会进入提示词。"""
    rendered = render_stage4_prompt(
        item.task,
        item.plan.variant,
        contexts=item.contexts if item.variant != "baseline_v2" else None,
        tool_evidence=item.tool_evidence if item.variant == "retrieval_tool_v2" else None,
    )
    return CallRequest(
        experiment_id=experiment_id,
        task_id=item.task["id"],
        variant=item.plan.variant,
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
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT.parents[1],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    return completed.stdout.strip()


def build_freeze_manifest(
    items: list[PreparedStage4Item],
    settings: LLMSettings,
    experiment_id: str,
    implementation_commit: str,
) -> dict[str, Any]:
    """记录足以重建 35 项请求计划的文件哈希和内容指纹。"""
    require_model_setting(settings)
    if settings.model != REQUIRED_MODEL:
        raise ValueError(f"阶段四冻结模型必须是 {REQUIRED_MODEL}。")
    tracked_paths = [
        *DEFAULT_CORPUS_PATHS,
        DEFAULT_EXPECTATIONS_PATH,
        DEFAULT_TOOL_CONTRACTS_PATH,
        PROJECT_ROOT / "data" / "splits" / "math_tasks_v2_holdout.jsonl",
        PROJECT_ROOT / "schemas" / "math_answer_v2.schema.json",
        PROJECT_ROOT / "src" / "stage4_evaluation.py",
        PROJECT_ROOT / "src" / "stage4_experiment.py",
        PROJECT_ROOT / "src" / "stage4_prompting.py",
        PROJECT_ROOT / "src" / "controlled_math_tools.py",
        PROJECT_ROOT / "src" / "codex_cli.py",
    ]
    file_hashes = {
        path.relative_to(PROJECT_ROOT).as_posix(): _sha256(path) for path in tracked_paths
    }
    requests = []
    for item in items:
        request, _ = build_request(experiment_id, settings.model, item)
        requests.append({
            "task_id": item.task["id"],
            "variant": item.variant,
            "prompt_version": request.prompt_version,
            "prompt_fingerprint": request.prompt_fingerprint,
            "retrieved_source_ids": request.allowed_source_ids,
            "expected_source_ids": item.expected_source_ids,
            "tool_evidence_ids": item.allowed_tool_evidence_ids,
        })
    manifest = {
        "title": "阶段四固定评测实验冻结清单",
        "experiment_id": experiment_id,
        "implementation_commit": implementation_commit,
        "model": settings.model,
        "execution_backend": "codex_cli",
        "reasoning_effort": REASONING_EFFORT,
        "task_count": len({item.task["id"] for item in items}),
        "planned_call_count": len(items),
        "variant_counts": dict(sorted(Counter(item.variant for item in items).items())),
        "tool_applicable_count": sum(item.variant == "retrieval_tool_v2" for item in items),
        "bm25": {"k1": BM25_K1, "b": BM25_B, "top_k": 3},
        "file_sha256": file_hashes,
        "items": requests,
        "evaluation_positioning": FIXED_EVALUATION_NOTE,
        "retry_policy": "每个计划键只允许一个初始调用；任何已记录状态在 resume 时都跳过。",
    }
    canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    manifest["manifest_fingerprint"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return manifest


def write_freeze_manifest(manifest: dict[str, Any], path: Path = DEFAULT_FREEZE_MANIFEST) -> None:
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def validate_frozen_manifest(
    items: list[PreparedStage4Item],
    settings: LLMSettings,
    experiment_id: str,
    path: Path = DEFAULT_FREEZE_MANIFEST,
) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError("阶段四冻结清单不存在；必须先执行 --freeze。")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    current = build_freeze_manifest(
        items, settings, experiment_id, str(frozen.get("implementation_commit", ""))
    )
    if frozen != current:
        raise ValueError("当前数据、提示词、工具、评测或实验矩阵与冻结清单不一致。")
    return frozen


def dry_run(
    items: list[PreparedStage4Item],
    settings: LLMSettings,
    experiment_id: str,
    *,
    require_frozen: bool = True,
) -> dict[str, Any]:
    """只构造计划与提示词；不运行 Codex 子进程或网络客户端。"""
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
        characters = len(request.system_prompt) + len(request.user_prompt)
        total_characters += characters
        details.append({
            "task_id": item.task["id"],
            "variant": item.variant,
            "prompt_version": request.prompt_version,
            "prompt_fingerprint": request.prompt_fingerprint,
            "input_character_count": characters,
            "retrieved_source_ids": request.allowed_source_ids,
            "tool_evidence_ids": item.allowed_tool_evidence_ids,
        })
    return {
        "mode": "dry-run（未初始化模型调用或发送请求）",
        "experiment_id": experiment_id,
        "frozen_manifest_valid": frozen is not None,
        "manifest_fingerprint": frozen.get("manifest_fingerprint") if frozen else None,
        "task_count": len({item.task["id"] for item in items}),
        "planned_call_count": len(items),
        "variant_counts": dict(sorted(Counter(item.variant for item in items).items())),
        "tool_applicable_count": sum(item.variant == "retrieval_tool_v2" for item in items),
        "configuration": {
            "model": settings.model,
            "execution_backend": "codex_cli",
            "reasoning_effort": REASONING_EFFORT,
            "codex_cli_available": codex_available,
            "prices_configured": settings.prices_ready,
        },
        "prompt_input_characters_total": total_characters,
        "estimated_prompt_tokens_range": [round(total_characters * 0.5), round(total_characters * 1.5)],
        "estimate_note": "估算不包含 Codex 系统上下文和推理 token，也不据此估造费用。",
        "items": details,
    }


def _parse_and_evaluate(
    item: PreparedStage4Item,
    result: CallResult,
    known_source_ids: set[str],
) -> tuple[ParseResultV2 | None, dict[str, Any]]:
    parsed = None
    if result.status == "success" and result.raw_response:
        parsed = parse_structured_answer_v2(
            result.raw_response,
            expected_task_id=item.task["id"],
            variant=item.plan.variant,
            allowed_source_ids=item.allowed_source_ids,
            allowed_tool_evidence_ids=item.allowed_tool_evidence_ids,
        )
    evaluation = evaluate_stage4_payload(
        item.task,
        parsed.answer if parsed else None,
        structure_passed=bool(parsed and parsed.passed),
        variant=item.plan.variant,
        known_source_ids=known_source_ids,
        retrieved_source_ids=item.allowed_source_ids,
        expected_source_ids=item.expected_source_ids,
        tool_evidence=item.tool_evidence,
    )
    return parsed, evaluation.to_dict()


def _is_systemic_api_error(result: CallResult) -> bool:
    text = " ".join(filter(None, (result.error_type, result.sanitized_error))).casefold()
    return any(pattern in text for pattern in (
        "authentication", "unauthorized", "invalid_api_key", "model_not_found",
        "unknown model", "unsupported model", "not found for model",
    ))


def execute(
    items: list[PreparedStage4Item],
    settings: LLMSettings,
    experiment_id: str,
    log_path: Path,
    known_source_ids: set[str],
    *,
    resume: bool,
    limit: int | None,
    adapter: CallAdapter | None = None,
) -> dict[str, Any]:
    """按冻结顺序最多执行一次每个实验键，并在每项结束后立即落盘。"""
    require_model_setting(settings)
    validate_frozen_manifest(items, settings, experiment_id)
    existing = load_run_records(log_path)
    if existing and not resume:
        raise ValueError("实验已有本地日志；检查后使用 --resume，避免重复调用。")
    observed_keys = {
        (record.get("experiment_id"), record.get("task_id"), record.get("variant"))
        for record in existing
    }
    pending = [
        item for item in items
        if (experiment_id, item.task["id"], item.variant) not in observed_keys
    ]
    if limit is not None:
        pending = pending[:limit]

    completed = 0
    consecutive_api_errors = 0
    stop_reason: str | None = None
    for item in pending:
        trace = StateTrace.start(item.plan.variant)
        trace.advance("context_ready", f"已固定 {len(item.contexts)} 条检索上下文。")
        if item.variant == "retrieval_tool_v2":
            if not item.tool_evidence or item.tool_evidence.get("status") != "success":
                failure = "tool_validation_error" if (
                    item.tool_evidence or {}
                ).get("status") == "validation_error" else "tool_execution_error"
                trace.fail(failure, "工具未生成成功证据，因此没有发送模型请求。")
                raise ValueError("冻结工具证据无效，阶段四不允许静默降级发送请求。")
            trace.advance("tool_ready", "恰好一条白名单工具证据已就绪。")

        assert settings.model is not None
        request, schema = build_request(experiment_id, settings.model, item)
        trace.advance("request_sent", "已发起一次独立 Codex CLI 调用。")
        result = adapter(settings, request, schema, item) if adapter else call_codex_cli(
            settings, request, schema, reasoning_effort=REASONING_EFFORT
        )
        if result.status == "api_error":
            trace.fail("api_error", result.error_type or "模型调用失败。")
        elif result.status == "empty_response":
            trace.fail("empty_response", "调用完成但没有可解析文本。")
        else:
            trace.advance("response_received", "已收到非空结构化响应文本。")

        parsed, evaluation = _parse_and_evaluate(item, result, known_source_ids)
        if result.status == "success":
            if parsed is None or parsed.answer is None:
                trace.fail("json_parse_error", "响应不是可读取的 JSON 对象。")
            elif parsed.errors:
                trace.fail("schema_error", "JSON 对象未通过阶段四本地契约。")
            else:
                trace.advance("parsed", "响应通过 JSON 与 v2 Schema 检查。")
                trace.advance("evaluated", "答案、引用和工具证据已经分层评测。")
                trace.advance("logged", "当前记录即将追加并刷新到本地日志。")

        record = build_run_record(
            request,
            result,
            settings,
            parsed.answer if parsed else None,
            parsed.errors if parsed else (["模型响应为空。"] if result.status == "empty_response" else []),
            evaluation,
            execution_backend="codex_cli",
            backend_details={"codex_reasoning_effort": REASONING_EFFORT, "stage": 4},
        )
        record.update({
            "state_trace": trace.states,
            "retrieval_source_ids": item.allowed_source_ids,
            "expected_source_ids": item.expected_source_ids,
            "tool_evidence": item.tool_evidence,
        })
        append_run_record(log_path, record)
        completed += 1

        if result.status == "api_error":
            consecutive_api_errors += 1
            if _is_systemic_api_error(result):
                stop_reason = "检测到鉴权、模型不可用或其他系统性 API 错误。"
                break
            if consecutive_api_errors >= 2:
                stop_reason = "连续两个实验项发生 API 错误，按持续性故障停止。"
                break
        else:
            consecutive_api_errors = 0

    all_records = load_run_records(log_path)
    planned_keys = {(experiment_id, item.task["id"], item.variant) for item in items}
    observed_after = {
        (record.get("experiment_id"), record.get("task_id"), record.get("variant"))
        for record in all_records
    }
    return {
        "planned_count": len(items),
        "executed_in_this_process": completed,
        "recorded_initial_items": len(planned_keys.intersection(observed_after)),
        "remaining_initial_items": len(planned_keys - observed_after),
        "stopped": stop_reason is not None,
        "stop_reason": stop_reason,
        "retry_note": "任何已有记录的键都不会由 --resume 自动重试。",
    }


def _rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator if denominator else None}


def _variant_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    checked_answers = [row for row in rows if row["evaluation"].get("short_answer_passed") is not None]
    citation_rows = [row for row in rows if row["variant"] != "baseline_v2"]
    tool_rows = [row for row in rows if row["variant"] == "retrieval_tool_v2"]
    return {
        "planned": len(rows),
        "call_success": _rate(sum(row["call_status"] == "success" for row in rows), len(rows)),
        "structure_pass": _rate(sum(row["evaluation"].get("structure_passed") is True for row in rows), len(rows)),
        "short_answer_pass": _rate(sum(row["evaluation"].get("short_answer_passed") is True for row in checked_answers), len(checked_answers)),
        "citation_present": _rate(sum(row["evaluation"].get("citation_present") is True for row in citation_rows), len(citation_rows)),
        "citation_known": _rate(sum(row["evaluation"].get("citation_known") is True for row in citation_rows), len(citation_rows)),
        "citation_retrieved": _rate(sum(row["evaluation"].get("citation_retrieved") is True for row in citation_rows), len(citation_rows)),
        "citation_expected_relevant": _rate(sum(row["evaluation"].get("citation_expected_relevant") is True for row in citation_rows), len(citation_rows)),
        "tool_execution_pass": _rate(sum(row["evaluation"].get("tool_execution_passed") is True for row in tool_rows), len(tool_rows)),
        "tool_answer_consistent": _rate(sum(row["evaluation"].get("tool_answer_consistent") is True for row in tool_rows), len(tool_rows)),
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
    }


def build_public_reports(
    tasks: list[dict[str, Any]],
    items: list[PreparedStage4Item],
    experiment_id: str,
    log_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    latest = {
        (record.get("experiment_id"), record.get("task_id"), record.get("variant")): record
        for record in load_run_records(log_path)
    }
    expected = {(experiment_id, item.task["id"], item.variant) for item in items}
    missing = sorted(expected - set(latest))
    if missing:
        raise ValueError(f"阶段四实验仍缺少 {len(missing)} 个初始实验项，不能生成完整报告。")
    item_map = {(item.task["id"], item.variant): item for item in items}
    public: list[dict[str, Any]] = []
    for item in items:
        raw = latest[(experiment_id, item.task["id"], item.variant)]
        public.append({
            "experiment_id": experiment_id,
            "task_id": item.task["id"],
            "topic": item.task["topic"],
            "task_type": item.task["task_type"],
            "question": item.task["question"],
            "variant": item.variant,
            "model": raw.get("model"),
            "execution_backend": raw.get("execution_backend"),
            "backend_details": raw.get("backend_details") or {},
            "prompt_version": raw.get("prompt_version"),
            "prompt_fingerprint": raw.get("prompt_fingerprint"),
            "retrieval_contexts": item.contexts,
            "expected_source_ids": item.expected_source_ids,
            "tool_evidence": raw.get("tool_evidence"),
            "call_status": raw.get("call_status"),
            "latency_ms": raw.get("latency_ms"),
            "token_usage": raw.get("token_usage") or {},
            "parsed_response": raw.get("parsed_response"),
            "structure_errors": raw.get("structure_errors") or [],
            "evaluation": raw.get("evaluation") or {},
            "state_trace": raw.get("state_trace") or [],
            "error_type": raw.get("error_type"),
            "sanitized_error": raw.get("sanitized_error"),
            "cost": raw.get("cost"),
            "cost_note": raw.get("cost_note"),
        })

    variants = {
        variant: _variant_stats([row for row in public if row["variant"] == variant])
        for variant in ("baseline_v2", "retrieval_v2", "retrieval_tool_v2")
    }
    keyed = {(row["task_id"], row["variant"]): row for row in public}
    paired: list[dict[str, Any]] = []
    for task in tasks:
        entry: dict[str, Any] = {
            "task_id": task["id"], "topic": task["topic"], "task_type": task["task_type"],
        }
        for variant in ("baseline_v2", "retrieval_v2", "retrieval_tool_v2"):
            row = keyed.get((task["id"], variant))
            if row:
                entry[variant] = {
                    "call_status": row["call_status"],
                    "structure_passed": row["evaluation"].get("structure_passed"),
                    "short_answer_passed": row["evaluation"].get("short_answer_passed"),
                    "citation_expected_relevant": row["evaluation"].get("citation_expected_relevant"),
                    "tool_answer_consistent": row["evaluation"].get("tool_answer_consistent"),
                    "confidence": row["evaluation"].get("confidence"),
                    "needs_review": row["evaluation"].get("needs_review"),
                    "error_types": row["evaluation"].get("error_types") or [],
                }
        paired.append(entry)
    call_success_count = sum(row["call_status"] == "success" for row in public)
    summary = {
        "title": "阶段四短答案、检索与受控工具固定评测实验",
        "experiment_id": experiment_id,
        "complete_initial_matrix": len(public) == 35,
        "all_calls_successful": call_success_count == 35,
        "task_count": len(tasks),
        "record_count": len(public),
        "call_success_count": call_success_count,
        "manual_explanation_review_performed": False,
        "explanation_review_status": "not_manually_reviewed",
        "configuration": {
            "model": public[0]["model"],
            "execution_backend": public[0]["execution_backend"],
            "reasoning_effort": (public[0]["backend_details"] or {}).get("codex_reasoning_effort"),
            "variants": ["baseline_v2", "retrieval_v2", "retrieval_tool_v2"],
        },
        "variants": variants,
        "paired_tasks": paired,
        "fixed_evaluation_positioning": FIXED_EVALUATION_NOTE,
        "limitations": [
            "15 条自编固定评测任务仍是小样本，不能外推为通用数学能力。",
            "这些任务在阶段四设计期间已经可见，因此不属于严格盲测集。",
            "explanation 未经人工数学复核；关键词覆盖不代表解释完整或证明严谨。",
            "引用 ID 合法、来自 Top-3 或属于预登记来源，都不等于引用内容必然支持结论。",
            "五个白名单工具只覆盖预先编码的确定性问题，不代表通用工具调用能力。",
            "Codex CLI 带有自身系统上下文，结果不能等同于直接 API 请求。",
            "没有选择性重跑结构或答案错误，也没有设置必须达到的准确率。",
        ],
    }
    return public, summary


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# 阶段四短答案、检索与受控工具固定评测实验",
        "",
        "我对 15 条固定评测任务运行 35 个独立实验项：确定性题比较 baseline、retrieval 与 retrieval-tool，概念题和解释题比较 baseline 与 retrieval。每个初始实验键最多调用一次。",
        "",
        f"- 实验 ID：`{summary['experiment_id']}`",
        f"- 模型：`{summary['configuration']['model']}`",
        f"- 后端：`{summary['configuration']['execution_backend']}`，reasoning effort：`{summary['configuration']['reasoning_effort']}`",
        f"- 初始矩阵记录：{summary['record_count']}/35；调用成功：{summary['call_success_count']}/35",
        "- explanation 人工数学复核：未进行",
        f"- 评测定位：{summary['fixed_evaluation_positioning']}",
        "",
        "## 分变体自动指标",
        "",
        "| 指标 | baseline_v2 | retrieval_v2 | retrieval_tool_v2 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, key in (
        ("调用成功", "call_success"), ("结构通过", "structure_pass"),
        ("短答案通过", "short_answer_pass"), ("引用存在", "citation_present"),
        ("引用已知", "citation_known"), ("引用来自 Top-3", "citation_retrieved"),
        ("引用命中预登记来源", "citation_expected_relevant"),
        ("工具执行成功", "tool_execution_pass"), ("回答与工具一致", "tool_answer_consistent"),
    ):
        values = []
        for variant in ("baseline_v2", "retrieval_v2", "retrieval_tool_v2"):
            metric = summary["variants"][variant][key]
            rate = "不适用" if metric["rate"] is None else f"{metric['rate']:.1%}"
            values.append(f"{metric['numerator']}/{metric['denominator']} ({rate})")
        lines.append(f"| {label} | {values[0]} | {values[1]} | {values[2]} |")
    lines.extend([
        "", "## 逐题对照", "",
        "| 任务 | 主题/题型 | baseline 答案 | retrieval 答案/引用 | tool 答案/一致性 |",
        "| --- | --- | --- | --- | --- |",
    ])
    for item in summary["paired_tasks"]:
        baseline = item["baseline_v2"]
        retrieval = item["retrieval_v2"]
        tool = item.get("retrieval_tool_v2")
        tool_text = "不适用" if tool is None else f"{tool['short_answer_passed']} / {tool['tool_answer_consistent']}"
        lines.append(
            f"| `{item['task_id']}` | {item['topic']} / {item['task_type']} | "
            f"{baseline['short_answer_passed']} | {retrieval['short_answer_passed']} / "
            f"{retrieval['citation_expected_relevant']} | {tool_text} |"
        )
    lines.extend(["", "## Token 与耗时", ""])
    for variant, stats in summary["variants"].items():
        lines.append(
            f"- `{variant}`：总 token {stats['tokens']['total']}，总耗时 {stats['latency_ms']['total']} ms，"
            f"高置信度自动失败 {stats['high_confidence_failure_count']}。"
        )
    lines.extend(["", "## 限制", ""])
    lines.extend(f"- {item}" for item in summary["limitations"])
    lines.append("")
    return "\n".join(lines)


def write_public_reports(records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    DEFAULT_PUBLIC_RESULTS.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records),
        encoding="utf-8", newline="\n",
    )
    DEFAULT_PUBLIC_SUMMARY.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    DEFAULT_PUBLIC_MARKDOWN.write_text(render_markdown(summary), encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="运行阶段四 15 题/35 项固定评测实验。")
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
    tasks, items, known_source_ids = load_prepared_items()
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
            "record_count": len(records), "all_calls_successful": summary["all_calls_successful"],
        }, ensure_ascii=False, indent=2))
        return 0
    summary = execute(
        items, settings, args.experiment_id, log_path, known_source_ids,
        resume=args.resume, limit=args.limit,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 2 if summary["stopped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

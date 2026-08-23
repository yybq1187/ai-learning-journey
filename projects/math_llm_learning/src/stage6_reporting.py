"""从阶段六本地日志生成脱敏逐题结果、冻结指标和中文总结。

本模块可以读取 Git 忽略的原始实验日志，但公开文件只保留复现实验结论所需的
字段。API key、请求 ID、原始响应、stdout/stderr、完整命令和本地路径都不会写入
公开报告。所有比例都显式保留分子与分母，避免把不同评测层混成一个“正确率”。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from evaluation_v4 import evaluate_typed_answer_v4
from stage5_evidence import load_and_validate_evidence_units, retrieve_with_evidence
from stage5_retrieval import load_stage5_retrieval_components
from stage6_experiment import (
    DEFAULT_RUN_LOG,
    EXPERIMENT_ID,
    EXECUTION_BACKEND,
    MODEL,
    PUBLIC_RESULTS,
    PUBLIC_SUMMARY,
    REASONING_EFFORT,
)
from task_data_v4 import PROJECT_ROOT, load_and_validate_tasks_v4, select_split_v4


SUMMARY_MD = PROJECT_ROOT / "reports" / "STAGE6_SUMMARY.md"
VARIANTS = ("baseline_v4", "retrieval_v4", "retrieval_tool_v4")
PRIVATE_PUBLIC_KEYS = {
    "reference_value", "comparison_domain", "numeric_equivalence_policy",
    "absolute_tolerance", "concept_grammar_id", "expected_source_ids",
    "expected_evidence_unit_ids", "tool_contract", "raw_response", "request_id",
}
WINDOWS_PATH_MARKERS = ("C:\\Users\\", "C:/Users/", "E:\\work\\", "E:/work/")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _ratio(numerator: int, denominator: int) -> dict[str, int | float]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "ratio": numerator / denominator if denominator else 0.0,
    }


def _metric(
    rows: list[dict[str, Any]],
    predicate: Callable[[dict[str, Any]], bool],
    eligible: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, int | float]:
    selected = [row for row in rows if eligible is None or eligible(row)]
    return _ratio(sum(predicate(row) for row in selected), len(selected))


def _citation_checks(
    task: dict[str, Any], parsed: dict[str, Any] | None,
    retrieved_source_ids: list[str], provided_unit_ids: list[str],
    known_units: dict[str, str],
) -> dict[str, Any]:
    citations = list((parsed or {}).get("citations") or [])
    sources = [citation.get("source_id") for citation in citations]
    units = [citation.get("evidence_unit_id") for citation in citations]
    expected_sources = set(task["expected_source_ids"])
    expected_units = set(task["expected_evidence_unit_ids"])
    retrieved = set(retrieved_source_ids)
    provided = set(provided_unit_ids)
    return {
        "citation_present": bool(citations),
        "citation_source_known": bool(citations) and all(source in known_units.values() for source in sources),
        "citation_source_retrieved": bool(citations) and all(source in retrieved for source in sources),
        "citation_unit_known": bool(citations) and all(unit in known_units for unit in units),
        "citation_unit_belongs_to_source": bool(citations) and all(
            known_units.get(unit) == source for source, unit in zip(sources, units)
        ),
        "citation_unit_provided": bool(citations) and all(unit in provided for unit in units),
        "citation_expected_relevant": bool(citations) and all(
            source in expected_sources or unit in expected_units
            for source, unit in zip(sources, units)
        ),
        "cited_source_ids": sources,
        "cited_evidence_unit_ids": units,
    }


def _tool_checks(
    task: dict[str, Any], parsed: dict[str, Any] | None,
    evidence: dict[str, Any] | None, grammars: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if evidence is None:
        return {
            "tool_execution_passed": None,
            "tool_evidence_id_valid": None,
            "tool_answer_consistent": None,
            "tool_reference_passed": None,
        }
    execution_passed = evidence.get("status") == "success"
    response_ids = list((parsed or {}).get("tool_evidence_ids") or [])
    evidence_id_valid = response_ids == [evidence.get("evidence_id")]
    if not execution_passed or parsed is None:
        return {
            "tool_execution_passed": execution_passed,
            "tool_evidence_id_valid": evidence_id_valid,
            "tool_answer_consistent": None,
            "tool_reference_passed": None,
        }
    tool_task = deepcopy(task)
    tool_task["reference_value"] = str(evidence.get("result_value", ""))
    answer_vs_tool = evaluate_typed_answer_v4(
        tool_task, parsed, structure_passed=True, grammars=grammars,
    )
    tool_payload = dict(parsed)
    tool_payload["answer_value"] = str(evidence.get("result_value", ""))
    tool_vs_reference = evaluate_typed_answer_v4(
        task, tool_payload, structure_passed=True, grammars=grammars,
    )
    return {
        "tool_execution_passed": execution_passed,
        "tool_evidence_id_valid": evidence_id_valid,
        "tool_answer_consistent": answer_vs_tool.typed_answer_passed,
        "tool_reference_passed": tool_vs_reference.typed_answer_passed,
    }


def _safe_tool(evidence: dict[str, Any] | None) -> dict[str, Any] | None:
    if evidence is None:
        return None
    return {
        key: evidence.get(key)
        for key in (
            "evidence_id", "task_id", "tool_name", "status", "normalized_input",
            "result_text", "result_value", "assumptions", "latency_ms", "error_type",
        )
    }


def _safe_telemetry(telemetry: dict[str, Any]) -> dict[str, Any]:
    """把本地完整遥测压缩成公开汇总，不复制输出内容或本地进程信息。"""

    return {
        "process_started": telemetry.get("process_started"),
        "process_launch_ms": telemetry.get("process_launch_ms"),
        "first_event_ms": telemetry.get("first_event_ms"),
        "last_event_ms": telemetry.get("last_event_ms"),
        "first_event_observed": telemetry.get("first_event_ms") is not None,
        "partial_output_observed": telemetry.get("partial_output_observed"),
        "event_count": telemetry.get("event_count"),
        "stdout_bytes": telemetry.get("stdout_bytes"),
        "stderr_bytes": telemetry.get("stderr_bytes"),
        "total_latency_ms": telemetry.get("total_latency_ms"),
        "timeout_layer": telemetry.get("timeout_layer"),
        "exit_code_category": telemetry.get("exit_code_category"),
    }


def build_public_rows(log_path: Path = DEFAULT_RUN_LOG) -> list[dict[str, Any]]:
    validation = load_and_validate_tasks_v4()
    evidence_validation = load_and_validate_evidence_units()
    if validation.errors or evidence_validation.errors:
        raise ValueError("阶段六任务或 evidence units 未通过校验。")
    tasks = select_split_v4(validation.records, "protocol_sealed_evaluation")
    task_by_id = {task["task_id"]: task for task in tasks}
    known_units = {
        unit["evidence_unit_id"]: source["source_id"]
        for source in evidence_validation.records
        for unit in source["evidence_units"]
    }
    index, evidence_map = load_stage5_retrieval_components()
    raw_rows = _read_jsonl(log_path)
    if len(raw_rows) != 50:
        raise ValueError(f"阶段六本地日志必须恰好为 50 条，实际为 {len(raw_rows)}。")
    public_rows: list[dict[str, Any]] = []
    for raw in raw_rows:
        task = task_by_id[raw["task_id"]]
        expected_contexts = (
            [] if raw["variant"] == "baseline_v4"
            else retrieve_with_evidence(index, task["question"], evidence_map, 3)
        )
        expected_sources = [context["source_id"] for context in expected_contexts]
        if expected_sources != raw.get("retrieved_source_ids", []):
            raise ValueError(f"{raw['task_id']} 的公开检索重建与冻结日志不一致。")
        provided_units = [
            unit["evidence_unit_id"]
            for context in expected_contexts
            for unit in context["evidence_units"]
        ]
        parsed = raw.get("parsed_response")
        evaluation = dict(raw.get("evaluation") or {})
        evaluation.update(_citation_checks(
            task, parsed, expected_sources, provided_units, known_units,
        ))
        evaluation.update(_tool_checks(
            task, parsed, raw.get("tool_evidence"), validation.grammars,
        ))
        public_rows.append({
            "experiment_id": raw["experiment_id"],
            "run_id": raw["run_id"],
            "task_id": task["task_id"],
            "topic": task["topic"],
            "task_type": task["task_type"],
            "answer_type": task["answer_type"],
            "question": task["question"],
            "robustness_pair_id": task["robustness_pair_id"],
            "pair_role": task["pair_role"],
            "variant": raw["variant"],
            "call_status": raw["call_status"],
            "terminal_state": raw["terminal_state"],
            "model": raw["model"],
            "execution_backend": raw["execution_backend"],
            "reasoning_effort": raw["reasoning_effort"],
            "prompt_version": raw["prompt_version"],
            "prompt_fingerprint": raw["prompt_fingerprint"],
            "retrieved_source_ids": expected_sources,
            "provided_evidence_unit_ids": provided_units,
            "retrieval_contexts": expected_contexts,
            "tool_evidence": _safe_tool(raw.get("tool_evidence")),
            "parsed_response": parsed,
            "structure_errors": list(raw.get("structure_errors") or []),
            "evaluation": evaluation,
            "token_usage": {
                "input_tokens": raw.get("input_tokens"),
                "output_tokens": raw.get("output_tokens"),
                "total_tokens": raw.get("total_tokens"),
            },
            "latency_ms": raw.get("latency_ms"),
            "telemetry": _safe_telemetry(raw.get("telemetry") or {}),
            "error_type": raw.get("error_type"),
            "sanitized_error": (
                "模型调用失败；详细脱敏诊断只保存在本地忽略日志。"
                if raw.get("sanitized_error") else None
            ),
            "state_trace_scope": "当前冻结日志只保存最终终态，没有保存完整转换序列。",
        })
    serialized = json.dumps(public_rows, ensure_ascii=False)
    forbidden = [marker for marker in WINDOWS_PATH_MARKERS if marker in serialized]
    if forbidden or "Bearer " in serialized or "Authorization" in serialized:
        raise ValueError("阶段六公开结果仍包含本地路径或认证信息。")
    if any(key in public_rows[0] for key in PRIVATE_PUBLIC_KEYS):
        raise ValueError("阶段六公开结果顶层包含私有评测字段。")
    return public_rows


def _answer_signature(row: dict[str, Any]) -> Any:
    evaluation = row["evaluation"]
    canonical = evaluation.get("canonical_value")
    if canonical:
        return (
            canonical.get("domain"), canonical.get("exact_fraction"),
            canonical.get("symbolic_text"), canonical.get("variable"),
        )
    return (
        evaluation.get("automatic_status"),
        tuple(evaluation.get("matched_required_concepts") or []),
        tuple(evaluation.get("missing_required_concepts") or []),
        tuple(evaluation.get("matched_forbidden_claims") or []),
        tuple(evaluation.get("negated_concept_mentions") or []),
    )


def _robustness_pairs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["robustness_pair_id"]][row["pair_role"]].append(row)
    reports: list[dict[str, Any]] = []
    for pair_id, roles in sorted(grouped.items()):
        originals = {row["variant"]: row for row in roles["original"]}
        variants = {row["variant"]: row for row in roles["variant"]}
        common = [variant for variant in VARIANTS if variant in originals and variant in variants]
        comparisons: list[dict[str, Any]] = []
        for variant in common:
            left, right = originals[variant], variants[variant]
            left_sources = set(left["retrieved_source_ids"])
            right_sources = set(right["retrieved_source_ids"])
            union = left_sources | right_sources
            comparisons.append({
                "variant": variant,
                "pair_answer_consistent": _answer_signature(left) == _answer_signature(right),
                "pair_tool_result_consistent": (
                    (left.get("tool_evidence") or {}).get("result_value")
                    == (right.get("tool_evidence") or {}).get("result_value")
                    if variant == "retrieval_tool_v4" else None
                ),
                "pair_tool_route_consistent": (
                    (left.get("tool_evidence") or {}).get("tool_name")
                    == (right.get("tool_evidence") or {}).get("tool_name")
                    if variant == "retrieval_tool_v4" else True
                ),
                "pair_structure_consistent": (
                    left["evaluation"].get("structure_passed")
                    == right["evaluation"].get("structure_passed")
                ),
                "pair_confidence_consistent": (
                    (left.get("parsed_response") or {}).get("confidence")
                    == (right.get("parsed_response") or {}).get("confidence")
                ),
                "pair_needs_review_consistent": (
                    left["evaluation"].get("needs_review")
                    == right["evaluation"].get("needs_review")
                ),
                "pair_retrieval_overlap": (
                    len(left_sources & right_sources) / len(union) if union else None
                ),
            })
        sample = next(iter(originals.values()))
        reports.append({
            "robustness_pair_id": pair_id,
            "topic": sample["topic"],
            "task_type": sample["task_type"],
            "original_task_id": next(iter(originals.values()))["task_id"],
            "variant_task_id": next(iter(variants.values()))["task_id"],
            "original_question": next(iter(originals.values()))["question"],
            "surface_variant_question": next(iter(variants.values()))["question"],
            "comparisons": comparisons,
        })
    return reports


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    validation = load_and_validate_tasks_v4()
    task_map = {
        task["task_id"]: task
        for task in select_split_v4(validation.records, "protocol_sealed_evaluation")
    }
    variants: dict[str, Any] = {}
    for variant in VARIANTS:
        selected = [row for row in rows if row["variant"] == variant]
        structured = lambda row: row["evaluation"].get("structure_passed") is True
        decided = lambda row: structured(row) and row["evaluation"].get("automatic_decision_made") is True
        retrieval = lambda row: variant != "baseline_v4" and structured(row)
        tool = lambda row: variant == "retrieval_tool_v4"
        variants[variant] = {
            "planned": _ratio(len(selected), len(selected)),
            "call_success": _metric(selected, lambda row: row["call_status"] == "success"),
            "structure_pass": _metric(selected, structured),
            "automatic_decision_coverage": _metric(
                selected, lambda row: row["evaluation"].get("automatic_decision_made") is True,
                structured,
            ),
            "typed_answer_pass": _metric(
                selected, lambda row: row["evaluation"].get("typed_answer_passed") is True,
                decided,
            ),
            "canonicalization_success": _metric(
                selected, lambda row: row["evaluation"].get("canonicalization_status") == "parsed",
                lambda row: structured(row) and row["task_type"] == "deterministic",
            ),
            "cross_representation_bridge_used": _metric(
                selected, lambda row: row["evaluation"].get("cross_representation_bridge_used") is True,
                lambda row: structured(row) and row["task_type"] == "deterministic",
            ),
            "citation_present": _metric(selected, lambda row: row["evaluation"].get("citation_present") is True, retrieval),
            "citation_source_known": _metric(selected, lambda row: row["evaluation"].get("citation_source_known") is True, retrieval),
            "citation_source_retrieved": _metric(selected, lambda row: row["evaluation"].get("citation_source_retrieved") is True, retrieval),
            "citation_unit_known": _metric(selected, lambda row: row["evaluation"].get("citation_unit_known") is True, retrieval),
            "citation_unit_belongs_to_source": _metric(selected, lambda row: row["evaluation"].get("citation_unit_belongs_to_source") is True, retrieval),
            "citation_unit_provided": _metric(selected, lambda row: row["evaluation"].get("citation_unit_provided") is True, retrieval),
            "citation_expected_relevant": _metric(selected, lambda row: row["evaluation"].get("citation_expected_relevant") is True, retrieval),
            "tool_execution_passed": _metric(selected, lambda row: row["evaluation"].get("tool_execution_passed") is True, tool),
            "tool_answer_consistent": _metric(selected, lambda row: row["evaluation"].get("tool_answer_consistent") is True, tool),
            "tool_reference_passed": _metric(selected, lambda row: row["evaluation"].get("tool_reference_passed") is True, tool),
            "high_confidence_failure_count": sum(row["evaluation"].get("high_confidence_failure") is True for row in selected),
            "needs_review_count": sum(row["evaluation"].get("needs_review") is True for row in selected),
            "timeout_layer_counts": dict(sorted(Counter(
                row["telemetry"].get("timeout_layer") or "none" for row in selected
            ).items())),
            "error_type_counts": dict(sorted(Counter(
                row.get("error_type") or "none" for row in selected
            ).items())),
            "tokens": {
                "input": sum((row["token_usage"].get("input_tokens") or 0) for row in selected),
                "output": sum((row["token_usage"].get("output_tokens") or 0) for row in selected),
                "total": sum((row["token_usage"].get("total_tokens") or 0) for row in selected),
            },
            "latency_ms": {
                "total": sum((row.get("latency_ms") or 0) for row in selected),
                "mean": sum((row.get("latency_ms") or 0) for row in selected) / len(selected),
            },
        }
    retrieval_rows = [row for row in rows if row["variant"] == "retrieval_v4"]
    recall_hits = sum(bool(
        set(row["retrieved_source_ids"]) & set(task_map[row["task_id"]]["expected_source_ids"])
    ) for row in retrieval_rows)
    concept_rows = [row for row in rows if row["task_type"] == "concept"]
    deterministic_rows = [row for row in rows if row["task_type"] == "deterministic"]
    return {
        "title": "阶段六统一数学值、概念语法与新封存实验汇总",
        "experiment_id": EXPERIMENT_ID,
        "configuration": {
            "model": MODEL,
            "execution_backend": EXECUTION_BACKEND,
            "reasoning_effort": REASONING_EFFORT,
            "automatic_retry_count": 0,
            "prices_configured": False,
        },
        "task_count": len({row["task_id"] for row in rows}),
        "record_count": len(rows),
        "unique_experiment_key_count": len({(row["experiment_id"], row["task_id"], row["variant"]) for row in rows}),
        "call_success_count": sum(row["call_status"] == "success" for row in rows),
        "structure_pass_count": sum(row["evaluation"].get("structure_passed") is True for row in rows),
        "automatic_decision_coverage": _metric(rows, lambda row: row["evaluation"].get("automatic_decision_made") is True, lambda row: row["evaluation"].get("structure_passed") is True),
        "typed_answer_pass": _metric(rows, lambda row: row["evaluation"].get("typed_answer_passed") is True, lambda row: row["evaluation"].get("automatic_decision_made") is True),
        "canonicalization_success": _metric(deterministic_rows, lambda row: row["evaluation"].get("canonicalization_status") == "parsed"),
        "cross_representation_bridge_used": _metric(deterministic_rows, lambda row: row["evaluation"].get("cross_representation_bridge_used") is True),
        "concept_grammar": {
            "record_count": len(concept_rows),
            "automatic_pass_count": sum(row["evaluation"].get("automatic_status") == "passed" for row in concept_rows),
            "automatic_fail_count": sum(row["evaluation"].get("automatic_status") == "failed" for row in concept_rows),
            "abstention_count": sum(row["evaluation"].get("automatic_status") == "needs_review" for row in concept_rows),
            "forbidden_claim_record_count": sum(bool(row["evaluation"].get("matched_forbidden_claims")) for row in concept_rows),
            "conflict_record_count": sum(bool(row["evaluation"].get("conflicting_claims")) for row in concept_rows),
            "negated_record_count": sum(bool(row["evaluation"].get("negated_concept_mentions")) for row in concept_rows),
        },
        "retrieval_recall_at_3": _ratio(recall_hits, len(retrieval_rows)),
        "variants": variants,
        "robustness_pairs": _robustness_pairs(rows),
        "timeout_layer_counts": dict(sorted(Counter(
            row["telemetry"].get("timeout_layer") or "none" for row in rows
        ).items())),
        "tokens": {
            "total": sum((row["token_usage"].get("total_tokens") or 0) for row in rows),
            "cost": None,
            "cost_note": "未配置输入与输出价格，因此只报告 token，不估算费用。",
        },
        "latency_ms": {
            "total": sum((row.get("latency_ms") or 0) for row in rows),
            "mean": sum((row.get("latency_ms") or 0) for row in rows) / len(rows),
        },
        "state_trace_limit": "冻结原始日志保存了终态但没有保存完整状态转换序列；这项实现缺口不会用推断轨迹掩盖。",
        "explanation_review_status": "not_manually_reviewed",
        "scope_notes": [
            "结构正确不等于数学正确；概念覆盖不等于解释严谨。",
            "工具正确不等于模型 explanation 正确；引用合法不等于内容支持整个结论。",
            "pair 一致不代表原题和变体都正确。",
            "正式任务是自编协议封存小样本，不是外部通用数学基准。",
            "阶段六是推理与评测工作流，不是模型训练、微调或开放式 Agent。",
        ],
        "public_sanitization": {
            "raw_response_included": False,
            "request_id_included": False,
            "stdout_stderr_included": False,
            "local_paths_included": False,
            "private_task_fields_included": False,
        },
    }


def _fmt(metric: dict[str, Any]) -> str:
    return f"{metric['numerator']}/{metric['denominator']}"


def write_public_reports(
    rows: list[dict[str, Any]], summary: dict[str, Any],
    results_path: Path = PUBLIC_RESULTS, summary_path: Path = PUBLIC_SUMMARY,
) -> None:
    results_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8", newline="\n",
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    variants = summary["variants"]
    text = f"""# 阶段六总结：统一数学值、概念语法与新封存实验

## 我想解决的问题

我在阶段五看到 `3.5` 与 `7/2` 的跨表示差异、有限概念同义表达和单一 CLI 总超时证据。阶段六因此先冻结统一数学值、概念语法和分层遥测，再运行新的协议封存任务；我没有训练或微调模型，也没有构建开放式 Agent。

## 我完成的实验

- 20 条正式任务，50 个唯一实验项；
- baseline/retrieval/retrieval-tool 分别为 20/20/10；
- 模型为 `{MODEL}`，Codex CLI，reasoning effort 为 `{REASONING_EFFORT}`；
- 每个计划项最多调用一次，自动重试次数为 0；
- 50/50 调用成功，50/50 结构通过，没有 timeout；
- 全部 explanation 标记为 `not_manually_reviewed`。

## 冻结自动评测结果

- 自动决策覆盖：{_fmt(summary['automatic_decision_coverage'])}；
- 已自动决定回答中的类型化答案通过：{_fmt(summary['typed_answer_pass'])}；
- 确定性回答 canonicalization 成功：{_fmt(summary['canonicalization_success'])}；
- 跨表示桥梁实际使用：{_fmt(summary['cross_representation_bridge_used'])}；
- baseline 类型化答案通过：{_fmt(variants['baseline_v4']['typed_answer_pass'])}；
- retrieval 类型化答案通过：{_fmt(variants['retrieval_v4']['typed_answer_pass'])}；
- retrieval-tool 类型化答案通过：{_fmt(variants['retrieval_tool_v4']['typed_answer_pass'])}。

概念语法的 20 个 baseline 与 20 个 retrieval 回答中，自动通过 {summary['concept_grammar']['automatic_pass_count']} 条、自动失败 {summary['concept_grammar']['automatic_fail_count']} 条、保守 abstention {summary['concept_grammar']['abstention_count']} 条。这个结果只描述预注册表达是否覆盖，不证明 explanation 完整或严谨。

## 工具、检索和引用

- 工具执行：{_fmt(variants['retrieval_tool_v4']['tool_execution_passed'])}；
- 回答与工具一致：{_fmt(variants['retrieval_tool_v4']['tool_answer_consistent'])}；
- 工具与冻结参考值一致：{_fmt(variants['retrieval_tool_v4']['tool_reference_passed'])}；
- 正式 BM25 Recall@3：{_fmt(summary['retrieval_recall_at_3'])}；
- retrieval source 来自本次 Top-3：{_fmt(variants['retrieval_v4']['citation_source_retrieved'])}；
- retrieval evidence unit 已实际提供：{_fmt(variants['retrieval_v4']['citation_unit_provided'])}；
- retrieval-tool source 来自本次 Top-3：{_fmt(variants['retrieval_tool_v4']['citation_source_retrieved'])}；
- retrieval-tool evidence unit 已实际提供：{_fmt(variants['retrieval_tool_v4']['citation_unit_provided'])}。

这些引用指标只检查 ID、归属和上下文关系，不代表引用内容支持整个回答。

## 资源与执行层

50 项共记录 {summary['tokens']['total']:,} tokens，累计调用延迟约 {summary['latency_ms']['total'] / 60000:.2f} 分钟。没有配置价格，所以不估算费用。所有调用的 timeout layer 都为 `none`。

冻结原始日志只保存了最终终态，没有保存完整状态转换序列。这是阶段六实现中的一个明确缺口；我没有用事后推断的轨迹代替真实日志证据。

## 我保留的限制

- 正式任务是 20 条自编协议封存样例，不是外部通用基准；
- 结构通过、数学答案通过和 explanation 严谨性是三个不同层次；
- 概念语法可能产生假阴性、假阳性或 abstention；
- 工具只覆盖五类预先编码的确定性问题；
- BM25 与引用 ID 检查不能证明内容支持；
- pair 一致不代表两条回答都正确；
- 阶段五 v4 回放属于结果后只读诊断，不能覆盖阶段五冻结工具一致性 8/10。
"""
    SUMMARY_MD.write_text(text, encoding="utf-8", newline="\n")


def main() -> int:
    rows = build_public_rows()
    summary = build_summary(rows)
    write_public_reports(rows, summary)
    print(json.dumps({
        "record_count": summary["record_count"],
        "call_success_count": summary["call_success_count"],
        "structure_pass_count": summary["structure_pass_count"],
        "automatic_decision_coverage": summary["automatic_decision_coverage"],
        "typed_answer_pass": summary["typed_answer_pass"],
        "tokens": summary["tokens"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""阶段七公开脱敏结果、检索、引用链、事件链和统计报告。"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from evaluation_v5 import brier_score, expected_calibration_error, mcnemar_exact, paired_bootstrap_accuracy
from stage6_codex_telemetry import CodexExecutionTelemetry, public_telemetry
from stage7_event_store import load_events, verify_chain
from stage7_experiment import EVENT_PATH, EXPERIMENT_ID, PUBLIC_RESULTS, PUBLIC_SUMMARY, RAW_RUN_PATH
from stage7_retrieval import Stage7Retriever, ranking_metrics
from task_data_v5 import PROJECT_ROOT, load_tasks_v5


RETRIEVAL_REPORT = PROJECT_ROOT / "reports" / "stage7_retrieval_evaluation.json"
CLAIM_REPORT = PROJECT_ROOT / "reports" / "stage7_claim_alignment.json"
EVENT_REPORT = PROJECT_ROOT / "reports" / "stage7_event_chain.json"
SUMMARY_MD = PROJECT_ROOT / "reports" / "STAGE7_SUMMARY.md"
BLIND_PACKET = PROJECT_ROOT / "reports" / "stage7_blind_review_packet.jsonl"
BLIND_TEMPLATE = PROJECT_ROOT / "reports" / "stage7_blind_review_template.md"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file(): return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_retrieval(retriever: Stage7Retriever) -> dict[str, Any]:
    tasks = load_tasks_v5(); contracts = json.loads((PROJECT_ROOT / "data" / "stage7_task_claim_contracts.json").read_text(encoding="utf-8"))
    details = []; totals = {method: Counter() for method in ("bm25", "dense", "hybrid")}
    for task in tasks:
        expected = set(contracts[task["task_id"]]["expected_source_ids"])
        bm = retriever.bm25(task["question"]); dense = retriever.dense(task["question"]); hybrid = retriever.hybrid(task["question"])
        row = {"task_id": task["task_id"], "split": task["split"], "topic": task["topic"], "methods": {}}
        for method, results in (("bm25", bm), ("dense", dense), ("hybrid", hybrid)):
            ids = [item["source_id"] for item in results]; metrics = ranking_metrics(ids, expected)
            row["methods"][method] = {"source_ids": ids, **metrics}
            for key, value in metrics.items(): totals[method][key] += value
        row["top5_overlap_bm25_hybrid"] = len(set(row["methods"]["bm25"]["source_ids"]) & set(row["methods"]["hybrid"]["source_ids"])) / 5
        details.append(row)
    aggregate = {method: {key: totals[method][key] / len(tasks) for key in ("recall_at_5", "mrr_at_5", "ndcg_at_5")} for method in totals}
    return {"task_count": len(tasks), "query_fields": ["question"], "top_k": 5,
            "parameters": {"bm25_k1": 1.5, "bm25_b": .75, "rrf_k": 60},
            "dense_index_ms": retriever.index_ms, "aggregate": aggregate, "tasks": details,
            "scope_note": "相似度和排名只表示检索相关性，不表示数学蕴含。事实卡与任务关联，结果不能外推为开放域检索性能。"}


def _safe_record(row: dict[str, Any]) -> dict[str, Any]:
    telemetry = row.get("telemetry") or {}
    public_tel = {
        "process_started": telemetry.get("process_started"), "first_event_observed": telemetry.get("first_event_ms") is not None,
        "partial_output_observed": telemetry.get("partial_output_observed"), "event_count": telemetry.get("event_count"),
        "latency_ms": telemetry.get("total_latency_ms"), "timeout_layer": telemetry.get("timeout_layer"),
        "exit_code_category": telemetry.get("exit_code_category"),
    }
    return {
        "experiment_id": row["experiment_id"], "run_id": row["run_id"], "task_id": row["task_id"],
        "topic": row["topic"], "task_type": row["task_type"], "variant": row["variant"],
        "model": row["model"], "backend": row["backend"], "reasoning_effort": row["reasoning_effort"],
        "prompt_version": row["prompt_version"], "prompt_fingerprint": row["prompt_fingerprint"],
        "retrieved_source_ids": row["retrieved_source_ids"], "retrieval_results": row.get("retrieval_results", []),
        "call_status": row["call_status"], "parsed_response": row.get("parsed_response"),
        "structure_errors": row.get("structure_errors", []), "evaluation": row.get("evaluation"),
        "input_tokens": row.get("input_tokens"), "output_tokens": row.get("output_tokens"),
        "total_tokens": row.get("total_tokens"), "latency_ms": row.get("latency_ms"),
        "error_type": row.get("error_type"), "terminal_state": row.get("terminal_state"), "telemetry": public_tel,
    }


def publish_results() -> list[dict[str, Any]]:
    safe = [_safe_record(row) for row in _read_jsonl(RAW_RUN_PATH)]
    PUBLIC_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_RESULTS.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in safe), encoding="utf-8", newline="\n")
    return safe


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    evaluations = [row["evaluation"] for row in rows if row.get("evaluation")]
    by_variant: dict[str, dict[str, Any]] = {}
    for variant in ("baseline_v5", "bm25_v5", "hybrid_v5"):
        subset = [row for row in rows if row["variant"] == variant]
        ev = [row["evaluation"] for row in subset if row.get("evaluation")]
        by_variant[variant] = {
            "planned": 20, "records": len(subset), "call_success": sum(row["call_status"] == "success" for row in subset),
            "structure_passed": sum(item["structure_passed"] for item in ev),
            "answer_choice_passed": sum(item["answer_choice_passed"] for item in ev),
            "automatic_decision_made": sum(item["automatic_decision_made"] for item in ev),
            "high_confidence_failure": sum(item["high_confidence_failure"] for item in ev),
            "needs_review": sum(item["needs_review"] is True for item in ev),
            "brier_score": brier_score(ev), "ece": expected_calibration_error(ev),
            "tokens": sum(row.get("total_tokens") or 0 for row in subset),
            "latency_ms": sum(row.get("latency_ms") or 0 for row in subset),
        }
    paired: dict[str, Any] = {}
    indexed = {(row["task_id"], row["variant"]): row for row in rows}
    for variant in ("bm25_v5", "hybrid_v5"):
        pairs = []
        for task_id in sorted({row["task_id"] for row in rows}):
            base = indexed.get((task_id, "baseline_v5")); other = indexed.get((task_id, variant))
            if base and other and base.get("evaluation") and other.get("evaluation"):
                pairs.append((base["evaluation"]["answer_choice_passed"], other["evaluation"]["answer_choice_passed"]))
        if pairs:
            a, b = map(list, zip(*pairs)); paired[variant] = {"n": len(pairs), "mcnemar_exact": mcnemar_exact(a, b), "bootstrap": paired_bootstrap_accuracy(a, b)}
    return {
        "experiment_id": EXPERIMENT_ID, "planned_calls": 60, "records": len(rows),
        "independent_human_review_status": "not_performed", "explanation_review_status": "not_manually_reviewed",
        "event_chain_valid": not verify_chain(load_events(EVENT_PATH)), "event_count": len(load_events(EVENT_PATH)),
        "variants": by_variant, "paired_statistics": paired,
        "limitations": ["正式集合来自外部公开题库，但不能视为 contamination-free 盲测。", "事实卡与任务关联，检索指标不是开放域检索能力。", "选项正确性与解释严谨性分开；解释未经人工复核。", "20 条正式任务仅用于描述性比较。"],
    }


def write_claim_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    retrieval = [row for row in rows if row["variant"] != "baseline_v5"]
    fields = ("citation_present", "citation_source_known", "citation_source_retrieved", "citation_unit_known",
              "citation_unit_provided", "citation_claim_known", "citation_claim_supported_by_unit",
              "citation_claim_expected_for_task")
    report = {"retrieval_records": len(retrieval), "independent_human_review_status": "not_performed",
              "metrics": {field: {"passed": sum(bool(row.get("evaluation", {}).get(field)) for row in retrieval), "denominator": len(retrieval)} for field in fields},
              "scope_note": "各层指标分别报告；claim 对齐不等同于独立人工数学审阅。"}
    CLAIM_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def write_event_report() -> dict[str, Any]:
    events = load_events(EVENT_PATH); errors = verify_chain(events)
    terminals = Counter(event["to_state"] for event in events if event["to_state"] in {"logged", "api_error", "empty_response", "json_parse_error", "schema_error", "request_outcome_unknown", "first_event_timeout", "idle_output_timeout", "total_execution_timeout"})
    report = {"event_count": len(events), "chain_valid": not errors, "errors": errors,
              "terminal_state_counts": dict(terminals), "last_event_hash": events[-1]["event_hash"] if events else None,
              "claim": "at-most-one-automatic-attempt；不声称跨崩溃 exactly-once。"}
    EVENT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def write_blind_packet(rows: list[dict[str, Any]]) -> None:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows: by_task[row["task_id"]].append(row)
    packet = []
    for index, task_id in enumerate(sorted(by_task), 1):
        for row in by_task[task_id]:
            response = row.get("parsed_response") or {}
            packet.append({"blind_item_id": f"blind-{index:02d}-{len(packet) % 3 + 1}", "task_id": task_id,
                           "short_answer": response.get("short_answer"), "explanation_summary": response.get("explanation_summary"),
                           "citations": response.get("citations", [])})
    BLIND_PACKET.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in packet[:20]), encoding="utf-8", newline="\n")
    BLIND_TEMPLATE.write_text("# 阶段七匿名盲审模板\n\n本模板没有预填审核结论。模型变体、标准答案和自动指标已从盲审包隐藏。\n\n| blind_item_id | 数学结论支持 | 解释清楚 | 引用支持 | 备注 |\n| --- | --- | --- | --- | --- |\n", encoding="utf-8", newline="\n")


def write_markdown(summary: dict[str, Any], retrieval: dict[str, Any]) -> None:
    lines = ["# 阶段七总结：外部任务、混合检索与可验证引用链", "",
             "我把正式评测从自编题迁移到固定 revision 的 MMLU-Pro math 题，并把核心答案判断改为标准选项比较。", "",
             "## 实验结果", "", f"- 计划调用：60；实际记录：{summary['records']}；", f"- 事件数：{summary['event_count']}；哈希链有效：{summary['event_chain_valid']}；"]
    for name, values in summary["variants"].items():
        lines.append(f"- `{name}`：调用成功 {values['call_success']}/20，结构通过 {values['structure_passed']}/20，选项通过 {values['answer_choice_passed']}/20，token {values['tokens']}。")
    lines += ["", "## 检索", ""]
    for name, values in retrieval["aggregate"].items():
        lines.append(f"- {name}：Recall@5={values['recall_at_5']:.3f}，MRR@5={values['mrr_at_5']:.3f}，nDCG@5={values['ndcg_at_5']:.3f}。")
    lines += ["", "## 边界", "", "- 我没有训练或微调模型，也没有构建开放式 Agent。", "- 解释没有经过独立人工严谨性审阅。", "- 独立人工盲审状态为 `not_performed`；匿名包和空白模板只为后续审核准备。", "- 事实卡与任务一一关联，因此检索结果不能外推到开放域。", "- 小样本统计只作描述，不据此夸大显著性。", ""]
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def generate_all(retriever: Stage7Retriever) -> dict[str, Any]:
    retrieval = evaluate_retrieval(retriever); RETRIEVAL_REPORT.write_text(json.dumps(retrieval, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    rows = publish_results(); summary = build_summary(rows); PUBLIC_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_claim_report(rows); write_event_report(); write_blind_packet(rows); write_markdown(summary, retrieval)
    return summary

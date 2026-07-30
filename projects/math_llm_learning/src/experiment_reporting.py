"""把本地原始运行日志转换为脱敏逐题结果和配对实验报告。

公开结果不包含原始响应、请求 ID、完整接口地址或本地日志路径。报告按任务与变体
保留最后一次记录，但会拒绝缺少任一计划项的正式汇总，避免把局部实验包装成完整
20 项结果。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from retrieval import retrieve_for_task
from run_experiment import build_experiment_items
from run_logging import experiment_log_path, load_run_records
from task_data import DEFAULT_DATA_PATH, load_and_validate_tasks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PUBLIC_RESULTS_PATH = PROJECT_ROOT / "reports" / "paired_experiment_results.jsonl"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "reports" / "paired_experiment_summary.json"
DEFAULT_MARKDOWN_PATH = PROJECT_ROOT / "reports" / "paired_experiment_report.md"


def _latest_by_key(records: Iterable[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """按日志顺序保留同一实验项的最后一次显式尝试。"""
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in records:
        key = (str(record.get("experiment_id")), str(record.get("task_id")), str(record.get("variant")))
        latest[key] = record
    return latest


def _public_record(
    raw: dict[str, Any],
    task: dict[str, Any],
    retrieval_contexts: list[dict[str, Any]],
) -> dict[str, Any]:
    """选择可以公开复查且不含连接细节的逐题字段。"""
    evaluation = raw.get("evaluation") or {}
    return {
        "experiment_id": raw.get("experiment_id"),
        "task_id": raw.get("task_id"),
        "topic": task["topic"],
        "question": task["question"],
        "answer_kind": task["evaluation"]["answer_kind"],
        "variant": raw.get("variant"),
        "model": raw.get("model"),
        "provider_label": raw.get("provider_label"),
        "execution_backend": raw.get("execution_backend", "openai_sdk"),
        "backend_details": raw.get("backend_details") or {},
        "api_mode": raw.get("api_mode"),
        "schema_mode": raw.get("schema_mode"),
        "prompt_version": raw.get("prompt_version"),
        "prompt_fingerprint": raw.get("prompt_fingerprint"),
        "allowed_source_ids": raw.get("allowed_source_ids") or [],
        "retrieval_contexts": retrieval_contexts,
        "call_status": raw.get("call_status"),
        "latency_ms": raw.get("latency_ms"),
        "token_usage": raw.get("token_usage"),
        "parsed_response": raw.get("parsed_response"),
        "structure_errors": raw.get("structure_errors") or [],
        "evaluation": evaluation,
        "error_type": raw.get("error_type"),
        "sanitized_error": raw.get("sanitized_error"),
        "cost": raw.get("cost"),
        "cost_note": raw.get("cost_note"),
    }


def _rate(numerator: int, denominator: int) -> dict[str, float | int | None]:
    """把分子、分母和比例一起保存，避免只给百分比而隐藏样本量。"""
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def _variant_summary(records: list[dict[str, Any]], tasks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """汇总单一实验变体的调用、答案、引用、token、耗时和错误。"""
    planned = len(records)
    call_successes = sum(record["call_status"] == "success" for record in records)
    structure_passes = sum(bool(record["evaluation"].get("structure_passed")) for record in records)
    answer_passes = sum(record["evaluation"].get("answer_passed") is True for record in records)
    answer_checked = sum(record["evaluation"].get("answer_passed") is not None for record in records)

    exact_records = [record for record in records if record["answer_kind"] == "exact"]
    exact_passes = sum(record["evaluation"].get("answer_passed") is True for record in exact_records)
    keyword_records = [record for record in records if record["answer_kind"] == "keyword_rubric"]
    required_keyword_count = sum(
        len(tasks[record["task_id"]]["evaluation"]["required_keywords"])
        for record in keyword_records
    )
    matched_keyword_count = sum(
        len(record["evaluation"].get("matched_keywords") or []) for record in keyword_records
    )

    citation_present = sum(bool(record["evaluation"].get("citation_present")) for record in records)
    citation_valid_checked = [
        record for record in records if record["evaluation"].get("citation_id_valid") is not None
    ]
    citation_valid = sum(
        record["evaluation"].get("citation_id_valid") is True for record in citation_valid_checked
    )
    tokens = [record.get("token_usage") or {} for record in records]
    latencies = [record["latency_ms"] for record in records if isinstance(record.get("latency_ms"), int)]
    error_counts = Counter(
        error for record in records for error in (record["evaluation"].get("error_types") or [])
    )
    costs = [record.get("cost") for record in records]
    cost_available = all(cost is not None for cost in costs)
    return {
        "planned_count": planned,
        "call_success": _rate(call_successes, planned),
        "structure_pass": _rate(structure_passes, planned),
        "automatic_answer_pass": _rate(answer_passes, answer_checked),
        "exact_answer_pass": _rate(exact_passes, len(exact_records)),
        "keyword_coverage": _rate(matched_keyword_count, required_keyword_count),
        "high_confidence_failure_count": sum(
            bool(record["evaluation"].get("high_confidence_failure")) for record in records
        ),
        "citation_present": _rate(citation_present, planned),
        "citation_id_valid": _rate(citation_valid, len(citation_valid_checked)),
        "tokens": {
            "input_total": sum(item.get("input_tokens") or 0 for item in tokens),
            "output_total": sum(item.get("output_tokens") or 0 for item in tokens),
            "total": sum(item.get("total_tokens") or 0 for item in tokens),
        },
        "latency_ms": {
            "total": sum(latencies),
            "mean": sum(latencies) / len(latencies) if latencies else None,
        },
        "cost": {
            "available": cost_available,
            "total": str(sum(float(cost["total_cost"]) for cost in costs)) if cost_available else None,
            "note": "按用户配置的单价汇总。" if cost_available else "未配置价格或 token 不完整，无法计算完整费用。",
        },
        "error_type_counts": dict(sorted(error_counts.items())),
    }


def build_public_experiment_report(
    experiment_id: str,
    log_path: Path,
    task_path: Path = DEFAULT_DATA_PATH,
    *,
    require_complete: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """读取指定实验日志，构造脱敏逐题记录与完整配对汇总。"""
    validation = load_and_validate_tasks(task_path)
    if validation.errors:
        raise ValueError("任务数据未通过校验：" + "；".join(validation.errors))
    tasks = {record["id"]: record for record in validation.records}
    planned_items = build_experiment_items(validation.records, "paired")
    expected_keys = {(experiment_id, item.record["id"], item.variant) for item in planned_items}
    latest = _latest_by_key(load_run_records(log_path))
    observed_keys = expected_keys.intersection(latest)
    missing_keys = sorted(expected_keys - observed_keys)
    if require_complete and missing_keys:
        raise ValueError(f"实验缺少 {len(missing_keys)} 个计划项，暂停生成正式汇总。")

    public_records: list[dict[str, Any]] = []
    for item in planned_items:
        key = (experiment_id, item.record["id"], item.variant)
        if key not in latest:
            continue
        contexts = retrieve_for_task(item.record, 3) if item.variant == "retrieval" else []
        public_records.append(_public_record(latest[key], item.record, contexts))

    baseline = [record for record in public_records if record["variant"] == "baseline"]
    retrieval = [record for record in public_records if record["variant"] == "retrieval"]
    paired: list[dict[str, Any]] = []
    by_key = {(record["task_id"], record["variant"]): record for record in public_records}
    for task_id in tasks:
        if (task_id, "baseline") not in by_key or (task_id, "retrieval") not in by_key:
            continue
        baseline_record = by_key[(task_id, "baseline")]
        retrieval_record = by_key[(task_id, "retrieval")]
        paired.append({
            "task_id": task_id,
            "topic": tasks[task_id]["topic"],
            "question": tasks[task_id]["question"],
            "baseline": {
                "call_status": baseline_record["call_status"],
                "structure_passed": baseline_record["evaluation"].get("structure_passed"),
                "answer_passed": baseline_record["evaluation"].get("answer_passed"),
                "error_types": baseline_record["evaluation"].get("error_types"),
                "confidence": baseline_record["evaluation"].get("confidence"),
            },
            "retrieval": {
                "call_status": retrieval_record["call_status"],
                "structure_passed": retrieval_record["evaluation"].get("structure_passed"),
                "answer_passed": retrieval_record["evaluation"].get("answer_passed"),
                "error_types": retrieval_record["evaluation"].get("error_types"),
                "confidence": retrieval_record["evaluation"].get("confidence"),
                "citation_present": retrieval_record["evaluation"].get("citation_present"),
                "citation_id_valid": retrieval_record["evaluation"].get("citation_id_valid"),
            },
        })

    failures = [
        record for record in public_records
        if record["call_status"] != "success" or not record["evaluation"].get("structure_passed")
        or record["evaluation"].get("answer_passed") is False
    ]
    successes = [
        record for record in public_records
        if record["call_status"] == "success" and record["evaluation"].get("structure_passed")
        and record["evaluation"].get("answer_passed") is True
    ]
    summary = {
        "title": "阶段二无检索/有检索配对实验",
        "experiment_id": experiment_id,
        "complete": len(public_records) == len(expected_keys),
        "planned_count": len(expected_keys),
        "public_record_count": len(public_records),
        "missing_items": [list(key[1:]) for key in missing_keys],
        "manual_review_performed": False,
        "scope_note": "解释未经人工复核；自动规则只检查结构、有限答案格式、关键词覆盖和引用 ID。",
        "configuration": {
            "model": public_records[0]["model"] if public_records else None,
            "provider_label": public_records[0]["provider_label"] if public_records else None,
            "execution_backend": public_records[0]["execution_backend"] if public_records else None,
            "backend_details": public_records[0]["backend_details"] if public_records else {},
            "api_mode": public_records[0]["api_mode"] if public_records else None,
            "schema_mode": public_records[0]["schema_mode"] if public_records else None,
        },
        "variants": {
            "baseline": _variant_summary(baseline, tasks),
            "retrieval": _variant_summary(retrieval, tasks),
        },
        "paired_tasks": paired,
        "success_samples": [
            {"task_id": record["task_id"], "variant": record["variant"], "parsed_response": record["parsed_response"]}
            for record in successes[:3]
        ],
        "failure_samples": [
            {
                "task_id": record["task_id"],
                "variant": record["variant"],
                "call_status": record["call_status"],
                "error_types": record["evaluation"].get("error_types"),
                "structure_errors": record["structure_errors"],
                "sanitized_error": record["sanitized_error"],
                "parsed_response": record["parsed_response"],
            }
            for record in failures[:5]
        ],
        "limitations": [
            "只有 10 条自编任务，不能作为通用数学能力基准。",
            "关键词覆盖不代表解释完整或证明严谨。",
            "引用 ID 合法不代表引用内容真正支持结论。",
            "BM25 只使用词项重合，不理解数学语义。",
            "本实验没有人工解释质量复核，因此不比较解释质量提升。",
            "若执行后端为 codex_cli，回答会受到 Codex 自身系统指令影响，不能等同于直接 API 请求。",
        ],
    }
    return public_records, summary


def render_experiment_markdown(summary: dict[str, Any]) -> str:
    """渲染第一人称中文配对实验报告。"""
    configuration = summary["configuration"]
    lines = [
        "# 阶段二无检索/有检索配对实验",
        "",
        "我对 10 条固定自编数学任务分别运行 baseline 与 retrieval，共 20 个独立实验项。每题固定先运行 baseline，再运行 retrieval；我没有为了提高结果而选择性重跑答案错误或结构错误。",
        "",
        f"- 实验 ID：`{summary['experiment_id']}`",
        f"- 模型：`{configuration['model']}`",
        f"- 执行后端：`{configuration['execution_backend']}`",
        f"- 后端参数：`{json.dumps(configuration['backend_details'], ensure_ascii=False, sort_keys=True)}`",
        f"- 接口模式：`{configuration['api_mode']}`",
        f"- Schema 模式：`{configuration['schema_mode']}`",
        f"- 完整记录：{summary['public_record_count']}/{summary['planned_count']}",
        "- 人工解释质量复核：未进行",
        "",
        "## 自动指标",
        "",
        "| 指标 | baseline | retrieval |",
        "| --- | ---: | ---: |",
    ]
    metric_rows = [
        ("调用成功率", "call_success"),
        ("结构通过率", "structure_pass"),
        ("自动答案通过率", "automatic_answer_pass"),
        ("精确答案通过率", "exact_answer_pass"),
        ("关键词覆盖率", "keyword_coverage"),
        ("引用存在率", "citation_present"),
        ("引用 ID 合法率", "citation_id_valid"),
    ]
    for label, key in metric_rows:
        values = []
        for variant in ("baseline", "retrieval"):
            metric = summary["variants"][variant][key]
            rate = "不适用" if metric["rate"] is None else f"{metric['rate']:.3f}"
            values.append(f"{metric['numerator']}/{metric['denominator']} ({rate})")
        lines.append(f"| {label} | {values[0]} | {values[1]} |")
    lines.extend([
        "",
        "## 逐题配对",
        "",
        "| 任务 | 主题 | baseline 结构/答案 | retrieval 结构/答案 | retrieval 引用存在/ID 合法 |",
        "| --- | --- | --- | --- | --- |",
    ])
    for item in summary["paired_tasks"]:
        baseline = item["baseline"]
        retrieval = item["retrieval"]
        lines.append(
            f"| {item['task_id']} | {item['topic']} | {baseline['structure_passed']}/{baseline['answer_passed']} | "
            f"{retrieval['structure_passed']}/{retrieval['answer_passed']} | "
            f"{retrieval['citation_present']}/{retrieval['citation_id_valid']} |"
        )
    lines.extend([
        "",
        "## 成本、token 与耗时",
        "",
    ])
    for variant in ("baseline", "retrieval"):
        stats = summary["variants"][variant]
        lines.append(
            f"- `{variant}`：输入 {stats['tokens']['input_total']} tokens，输出 {stats['tokens']['output_total']} tokens，"
            f"总耗时 {stats['latency_ms']['total']} ms；{stats['cost']['note']}"
        )
    lines.extend([
        "",
        "## 解释边界",
        "",
    ])
    lines.extend(f"- {limitation}" for limitation in summary["limitations"])
    lines.append("")
    return "\n".join(lines)


def write_public_reports(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    results_path: Path,
    summary_path: Path,
    markdown_path: Path,
) -> None:
    """写入脱敏 JSONL、JSON 汇总和中文 Markdown。"""
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
        newline="\n",
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_experiment_markdown(summary), encoding="utf-8", newline="\n")


def main() -> int:
    """从被忽略的本地日志生成正式公开报告。"""
    parser = argparse.ArgumentParser(description="生成阶段二配对实验公开报告。")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--results", type=Path, default=DEFAULT_PUBLIC_RESULTS_PATH)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN_PATH)
    args = parser.parse_args()
    log_path = args.log or experiment_log_path(args.experiment_id)
    try:
        records, summary = build_public_experiment_report(
            args.experiment_id, log_path, args.tasks, require_complete=True
        )
    except ValueError as exc:
        print(f"暂停生成正式汇总：{exc}")
        return 1
    write_public_reports(records, summary, args.results, args.summary, args.markdown)
    print(f"已生成 {summary['public_record_count']} 条脱敏逐题记录。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

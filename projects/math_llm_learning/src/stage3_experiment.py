"""规划、执行和汇总阶段三受控 20 题配对实验。

这个脚本把真实调用与 Notebook 分离。默认 ``--dry-run`` 只锁定题目、提示词、检索
上下文和估算输入量；只有显式 ``--execute`` 才允许调用 Codex CLI。原始日志仍写入
Git 忽略的 artifacts，公开结果只包含脱敏字段。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from codex_cli import call_codex_cli
from evaluation_v2 import evaluate_payload_v2
from llm_api import CallRequest, CallResult
from prompting import load_prompt_template, render_prompt
from retrieval import retrieve_for_task
from run_logging import append_run_record, build_run_record, existing_statuses, experiment_log_path, load_run_records
from settings import LLMSettings, load_settings, require_model_setting
from structured_output import parse_structured_answer
from task_data_v2 import DEFAULT_DATA_PATH, load_and_validate_tasks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUBSET_PATH = PROJECT_ROOT / "data" / "stage3_experiment_subset.json"
DEFAULT_EXPERIMENT_ID = "stage3-codex-terra-paired-v1"
DEFAULT_PUBLIC_RESULTS = PROJECT_ROOT / "reports" / "stage3_paired_results.jsonl"
DEFAULT_PUBLIC_SUMMARY = PROJECT_ROOT / "reports" / "stage3_paired_summary.json"
DEFAULT_PUBLIC_MARKDOWN = PROJECT_ROOT / "reports" / "stage3_paired_report.md"
Variant = Literal["baseline", "retrieval"]
CallAdapter = Callable[[LLMSettings, CallRequest, dict[str, Any]], CallResult]


@dataclass(frozen=True)
class Stage3Item:
    task: dict[str, Any]
    variant: Variant
    contexts: list[dict[str, Any]]

    @property
    def prompt_version(self) -> str:
        return "math_answer_v1" if self.variant == "baseline" else "math_answer_rag_v1"

    @property
    def allowed_source_ids(self) -> list[str]:
        return [context["source_id"] for context in self.contexts]


def load_subset(path: Path = DEFAULT_SUBSET_PATH) -> dict[str, Any]:
    subset = json.loads(path.read_text(encoding="utf-8"))
    ids = subset.get("task_ids")
    if not isinstance(ids, list) or len(ids) != 20 or len(set(ids)) != 20 or any(not isinstance(item, str) for item in ids):
        raise ValueError("阶段三真实实验子集必须恰好包含 20 个唯一任务 ID。")
    return subset


def load_experiment_tasks(
    task_path: Path = DEFAULT_DATA_PATH,
    subset_path: Path = DEFAULT_SUBSET_PATH,
) -> list[dict[str, Any]]:
    validation = load_and_validate_tasks(task_path)
    if validation.errors:
        raise ValueError("任务数据未通过校验：" + "；".join(validation.errors))
    subset = load_subset(subset_path)
    by_id = {task["id"]: task for task in validation.records}
    missing = [task_id for task_id in subset["task_ids"] if task_id not in by_id]
    if missing:
        raise ValueError("实验子集包含未知任务：" + "、".join(missing))
    tasks = [by_id[task_id] for task_id in subset["task_ids"]]
    topic_counts = Counter(task["topic"] for task in tasks)
    type_counts = Counter(task["task_type"] for task in tasks)
    if set(topic_counts.values()) != {4} or set(topic_counts) != {"algebra", "calculus", "linear_algebra", "probability", "statistics"}:
        raise ValueError(f"20 题子集必须每个主题 4 条，实际为 {dict(topic_counts)}。")
    if type_counts != Counter({"deterministic": 10, "concept": 5, "explanation": 5}):
        raise ValueError(f"20 题子集必须为 10/5/5，实际为 {dict(type_counts)}。")
    if any(task["split"] == "holdout" for task in tasks):
        raise ValueError("受控实验不能使用 holdout；holdout 保留给后续独立验证。")
    return tasks


def build_items(tasks: list[dict[str, Any]]) -> list[Stage3Item]:
    """固定为每题先 baseline、后 retrieval，不共享会话。"""
    items: list[Stage3Item] = []
    for task in tasks:
        items.append(Stage3Item(task, "baseline", []))
        items.append(Stage3Item(task, "retrieval", retrieve_for_task(task, top_k=3)))
    return items


def build_request(experiment_id: str, model: str, item: Stage3Item) -> tuple[CallRequest, dict[str, Any]]:
    template = load_prompt_template(item.prompt_version)
    rendered = render_prompt(item.task, template, contexts=item.contexts if item.variant == "retrieval" else None)
    return CallRequest(
        experiment_id=experiment_id,
        task_id=item.task["id"],
        variant=item.variant,
        model=model,
        prompt_version=rendered.version,
        prompt_fingerprint=rendered.fingerprint,
        system_prompt=rendered.system_prompt,
        user_prompt=rendered.user_prompt,
        allowed_source_ids=item.allowed_source_ids,
    ), template.output_schema


def dry_run(items: list[Stage3Item], settings: LLMSettings, experiment_id: str) -> dict[str, Any]:
    model = settings.model or "未配置"
    details: list[dict[str, Any]] = []
    total_characters = 0
    for item in items:
        request, _ = build_request(experiment_id, model, item)
        characters = len(request.system_prompt) + len(request.user_prompt)
        total_characters += characters
        details.append({
            "task_id": request.task_id,
            "variant": request.variant,
            "prompt_version": request.prompt_version,
            "prompt_fingerprint": request.prompt_fingerprint,
            "input_character_count": characters,
            "allowed_source_ids": request.allowed_source_ids,
        })
    # 中文 token 与字符并非固定一一对应，因此只给宽区间，不伪造精确费用。
    return {
        "mode": "dry-run（不会初始化调用客户端或发送请求）",
        "experiment_id": experiment_id,
        "planned_call_count": len(items),
        "configuration": settings.public_summary() | {"execution_backend": "codex_cli", "reasoning_effort": "low"},
        "prompt_input_characters_total": total_characters,
        "estimated_prompt_tokens_range": [round(total_characters * 0.5), round(total_characters * 1.5)],
        "estimate_note": "这里只估算应用提示词，不包含 Codex 系统上下文和推理 token；不据此估造费用。",
        "items": details,
    }


def execute(
    items: list[Stage3Item],
    settings: LLMSettings,
    experiment_id: str,
    log_path: Path,
    *,
    resume: bool,
    limit: int | None,
    adapter: CallAdapter | None = None,
) -> dict[str, Any]:
    require_model_setting(settings)
    existing = load_run_records(log_path)
    if existing and not resume:
        raise ValueError("实验已有本地日志；检查后使用 --resume，避免重复调用。")
    statuses = existing_statuses(existing)
    pending = [item for item in items if statuses.get((experiment_id, item.task["id"], item.variant)) != "success"]
    if limit is not None:
        pending = pending[:limit]
    completed = 0
    stopped = False
    for item in pending:
        assert settings.model is not None
        request, schema = build_request(experiment_id, settings.model, item)
        result = adapter(settings, request, schema) if adapter else call_codex_cli(
            settings, request, schema, reasoning_effort="low"
        )
        parsed = None
        parsed_response = None
        structure_errors: list[str] = []
        if result.status == "success" and result.raw_response:
            parsed = parse_structured_answer(
                result.raw_response,
                expected_task_id=request.task_id,
                allowed_source_ids=request.allowed_source_ids,
            )
            parsed_response = parsed.answer
            structure_errors = parsed.errors
        evaluation = evaluate_payload_v2(
            item.task,
            parsed_response,
            structure_passed=bool(parsed and parsed.passed),
            variant=item.variant,
            allowed_source_ids=request.allowed_source_ids,
        )
        record = build_run_record(
            request,
            result,
            settings,
            parsed_response,
            structure_errors,
            evaluation.to_dict(),
            execution_backend="codex_cli",
            backend_details={"codex_reasoning_effort": "low", "stage": 3},
        )
        append_run_record(log_path, record)
        completed += 1
        if result.status == "api_error":
            stopped = True
            break
    return {
        "planned_count": len(items),
        "executed_in_this_process": completed,
        "successful_already_or_now": sum(
            status == "success" for status in existing_statuses(load_run_records(log_path)).values()
        ),
        "stopped_on_api_error": stopped,
    }


def _rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator if denominator else None}


def build_public_reports(
    tasks: list[dict[str, Any]],
    items: list[Stage3Item],
    experiment_id: str,
    log_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    latest = {
        (record["experiment_id"], record["task_id"], record["variant"]): record
        for record in load_run_records(log_path)
    }
    expected = {(experiment_id, item.task["id"], item.variant) for item in items}
    missing = sorted(expected - set(latest))
    if missing:
        raise ValueError(f"真实实验缺少 {len(missing)} 个计划项，不能生成完整报告。")
    task_map = {task["id"]: task for task in tasks}
    context_map = {(item.task["id"], item.variant): item.contexts for item in items}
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
            "allowed_source_ids": raw.get("allowed_source_ids") or [],
            "retrieval_contexts": context_map[(item.task["id"], item.variant)],
            "call_status": raw.get("call_status"),
            "latency_ms": raw.get("latency_ms"),
            "token_usage": raw.get("token_usage") or {},
            "parsed_response": raw.get("parsed_response"),
            "structure_errors": raw.get("structure_errors") or [],
            "evaluation_v2": raw.get("evaluation") or {},
            "cost": raw.get("cost"),
            "cost_note": raw.get("cost_note"),
        })

    variant_stats: dict[str, Any] = {}
    for variant in ("baseline", "retrieval"):
        subset = [row for row in public if row["variant"] == variant]
        auto_checked = [row for row in subset if row["evaluation_v2"].get("answer_passed") is not None]
        deterministic = [row for row in subset if row["task_type"] == "deterministic"]
        concept = [row for row in subset if row["task_type"] == "concept"]
        citations_checked = [row for row in subset if row["evaluation_v2"].get("citation_id_valid") is not None]
        variant_stats[variant] = {
            "call_success": _rate(sum(row["call_status"] == "success" for row in subset), len(subset)),
            "structure_pass": _rate(sum(row["evaluation_v2"].get("structure_passed") is True for row in subset), len(subset)),
            "automatic_answer_pass": _rate(sum(row["evaluation_v2"].get("answer_passed") is True for row in auto_checked), len(auto_checked)),
            "deterministic_pass": _rate(sum(row["evaluation_v2"].get("answer_passed") is True for row in deterministic), len(deterministic)),
            "concept_pass": _rate(sum(row["evaluation_v2"].get("answer_passed") is True for row in concept), len(concept)),
            "needs_review": _rate(sum(row["evaluation_v2"].get("needs_review") is True for row in subset), len(subset)),
            "citation_present": _rate(sum(row["evaluation_v2"].get("citation_present") is True for row in subset), len(subset)),
            "citation_id_valid": _rate(sum(row["evaluation_v2"].get("citation_id_valid") is True for row in citations_checked), len(citations_checked)),
            "high_confidence_failure_count": sum(row["evaluation_v2"].get("high_confidence_failure") is True for row in subset),
            "surface_status_counts": dict(sorted(Counter(row["evaluation_v2"].get("surface_status") for row in subset).items())),
            "tokens": {
                "input_total": sum((row["token_usage"].get("input_tokens") or 0) for row in subset),
                "output_total": sum((row["token_usage"].get("output_tokens") or 0) for row in subset),
                "total": sum((row["token_usage"].get("total_tokens") or 0) for row in subset),
            },
            "latency_ms_total": sum(row["latency_ms"] or 0 for row in subset),
        }
    retrieval_support: dict[str, Any] = {
        "reviewed": True,
        "status_counts": {},
        "note": "逐条核对 retrieval 回答中的核心引用 claim 与固定教材片段；未复核 baseline（无引用）。",
    }
    audit_path = PROJECT_ROOT / "data" / "audits" / "stage3_experiment_audit.jsonl"
    if audit_path.is_file():
        audit_rows = [
            row for row in (
                json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()
            )
            if row.get("variant") == "retrieval"
        ]
        expected_audit_ids = {task["id"] for task in tasks}
        observed_audit_ids = {row.get("task_id") for row in audit_rows}
        if observed_audit_ids != expected_audit_ids or len(audit_rows) != len(tasks):
            raise ValueError("阶段三引用支持复核必须恰好覆盖 20 条 retrieval 回答。")
        retrieval_support["status_counts"] = dict(sorted(Counter(row["citation_support_status"] for row in audit_rows).items()))
        retrieval_support["details"] = audit_rows
    else:
        retrieval_support = {
            "reviewed": False,
            "status_counts": {"not_reviewed": len(tasks)},
            "note": "尚未执行内容支持复核；引用存在与 ID 合法不能代表引用内容支持结论。",
        }
    paired = []
    keyed = {(row["task_id"], row["variant"]): row for row in public}
    for task in tasks:
        baseline = keyed[(task["id"], "baseline")]
        retrieval = keyed[(task["id"], "retrieval")]
        paired.append({
            "task_id": task["id"],
            "topic": task["topic"],
            "task_type": task["task_type"],
            "baseline_status": baseline["evaluation_v2"].get("automatic_status"),
            "retrieval_status": retrieval["evaluation_v2"].get("automatic_status"),
            "baseline_surface": baseline["evaluation_v2"].get("surface_status"),
            "retrieval_surface": retrieval["evaluation_v2"].get("surface_status"),
            "retrieval_citation_present": retrieval["evaluation_v2"].get("citation_present"),
            "retrieval_citation_id_valid": retrieval["evaluation_v2"].get("citation_id_valid"),
        })
    summary = {
        "title": "阶段三 20 题受控真实配对实验",
        "experiment_id": experiment_id,
        "complete": True,
        "task_count": len(tasks),
        "record_count": len(public),
        "manual_explanation_review_performed": False,
        "configuration": {
            "model": public[0]["model"],
            "execution_backend": public[0]["execution_backend"],
            "backend_details": public[0]["backend_details"],
        },
        "variants": variant_stats,
        "retrieval_citation_support_audit": retrieval_support,
        "paired_tasks": paired,
        "limitations": [
            "20 条分层自编任务仍然是小样本，不能外推为通用数学能力。",
            "解释和短证明没有人工质量复核，只报告 needs_review 与概念覆盖。",
            "引用 ID 存在或合法不代表引用内容必然支持结论；内容支持需另行复核。",
            "Codex CLI 带有自身系统上下文，结果不能等同于直接 API 调用。",
            "没有选择性重跑错误答案，也没有设置必须达到的准确率。",
        ],
    }
    return public, summary


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# 阶段三 20 题受控真实配对实验",
        "",
        "我在离线校准通过后，对 20 条分层任务分别运行 baseline 和 retrieval，共 40 个独立调用。顺序固定为每题先 baseline 后 retrieval，没有为了改善结果选择性重跑。",
        "",
        f"- 实验 ID：`{summary['experiment_id']}`",
        f"- 模型：`{summary['configuration']['model']}`",
        f"- 后端：`{summary['configuration']['execution_backend']}`",
        f"- 完整记录：{summary['record_count']}/40",
        "- 人工解释质量复核：未进行",
        "",
        "| 指标 | baseline | retrieval |",
        "| --- | ---: | ---: |",
    ]
    for label, key in (
        ("调用成功", "call_success"), ("结构通过", "structure_pass"),
        ("自动答案通过", "automatic_answer_pass"), ("确定性任务通过", "deterministic_pass"),
        ("概念任务通过", "concept_pass"), ("需要复核", "needs_review"),
        ("引用存在", "citation_present"), ("引用 ID 合法", "citation_id_valid"),
    ):
        values = []
        for variant in ("baseline", "retrieval"):
            metric = summary["variants"][variant][key]
            rate = "不适用" if metric["rate"] is None else f"{metric['rate']:.1%}"
            values.append(f"{metric['numerator']}/{metric['denominator']} ({rate})")
        lines.append(f"| {label} | {values[0]} | {values[1]} |")
    lines.extend(["", "## 逐题配对", "", "| 任务 | 主题/题型 | baseline | retrieval | retrieval 引用 |", "| --- | --- | --- | --- | --- |"])
    for item in summary["paired_tasks"]:
        lines.append(
            f"| {item['task_id']} | {item['topic']} / {item['task_type']} | {item['baseline_status']} ({item['baseline_surface']}) | "
            f"{item['retrieval_status']} ({item['retrieval_surface']}) | {item['retrieval_citation_present']} / {item['retrieval_citation_id_valid']} |"
        )
    support = summary["retrieval_citation_support_audit"]
    lines.extend([
        "",
        "## 引用内容支持复核",
        "",
        f"- 是否逐条复核：{support['reviewed']}",
        f"- 状态计数：`{json.dumps(support['status_counts'], ensure_ascii=False, sort_keys=True)}`",
        f"- 说明：{support['note']}",
    ])
    lines.extend(["", "## 限制", ""])
    lines.extend(f"- {item}" for item in summary["limitations"])
    lines.append("")
    return "\n".join(lines)


def write_public_reports(records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    DEFAULT_PUBLIC_RESULTS.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records), encoding="utf-8", newline="\n")
    DEFAULT_PUBLIC_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    DEFAULT_PUBLIC_MARKDOWN.write_text(render_markdown(summary), encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="运行阶段三 20 题受控配对实验。")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--report", action="store_true")
    parser.add_argument("--experiment-id", default=DEFAULT_EXPERIMENT_ID)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必须大于 0。")
    tasks = load_experiment_tasks()
    items = build_items(tasks)
    settings = load_settings()
    log_path = experiment_log_path(args.experiment_id)
    if args.dry_run:
        print(json.dumps(dry_run(items, settings, args.experiment_id), ensure_ascii=False, indent=2))
        return 0
    if args.report:
        records, summary = build_public_reports(tasks, items, args.experiment_id, log_path)
        write_public_reports(records, summary)
        print(json.dumps({"record_count": len(records), "complete": summary["complete"]}, ensure_ascii=False, indent=2))
        return 0
    summary = execute(items, settings, args.experiment_id, log_path, resume=args.resume, limit=args.limit)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 2 if summary["stopped_on_api_error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

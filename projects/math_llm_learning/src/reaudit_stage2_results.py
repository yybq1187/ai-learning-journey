"""用分层规则与独立复核重新审计阶段二 20 条真实回答。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from evaluation_v2 import evaluate_payload_v2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK_PATH = PROJECT_ROOT / "data" / "tasks" / "math_llm_tasks.jsonl"
RESULT_PATH = PROJECT_ROOT / "reports" / "paired_experiment_results.jsonl"
AUDIT_PATH = PROJECT_ROOT / "data" / "audits" / "stage2_independent_audit.jsonl"
OUTPUT_JSONL = PROJECT_ROOT / "reports" / "stage2_reaudit_results.jsonl"
OUTPUT_SUMMARY = PROJECT_ROOT / "reports" / "stage2_reaudit_summary.json"
OUTPUT_MARKDOWN = PROJECT_ROOT / "reports" / "stage2_reaudit_report.md"


STAGE2_VERIFICATION = {
    "s2-task-001": {"method": "symbolic", "reference_answer": "x=3", "allowed_symbols": ["x"]},
    "s2-task-002": {"method": "review", "reference_answer": "实数平方非负，所以和严格为正。", "concept_groups": [
        {"group_id": "square-nonnegative", "alternatives": ["x^2≥0", "x²≥0", "平方都满足", "平方的非负性"]},
        {"group_id": "strict-positive", "alternatives": ["≥4>0", "至少为4", "严格大于0"]},
    ]},
    "s2-task-003": {"method": "symbolic", "reference_answer": "2*x", "allowed_symbols": ["x"]},
    "s2-task-004": {"method": "review", "reference_answer": "闭区间连续，开区间可导。", "concept_groups": [
        {"group_id": "closed-continuity", "alternatives": ["闭区间 [a,b] 上连续", "闭区间[a,b]上连续"]},
        {"group_id": "open-differentiability", "alternatives": ["开区间 (a,b) 内可导", "开区间(a,b)内可导"]},
    ]},
    "s2-task-005": {"method": "numeric", "reference_answer": "4"},
    "s2-task-006": {"method": "review", "reference_answer": "存在非平凡的零线性组合。", "concept_groups": [
        {"group_id": "nontrivial", "alternatives": ["不全为零的系数", "系数不全为零", "非平凡"]},
        {"group_id": "zero-combination", "alternatives": ["线性组合等于零", "线性组合为零", "零线性组合"]},
    ]},
    "s2-task-007": {"method": "numeric", "reference_answer": "1/4"},
    "s2-task-008": {"method": "review", "reference_answer": "独立性给出 P(A∩B)=P(A)P(B)。", "concept_groups": [
        {"group_id": "independence", "alternatives": ["独立"]},
        {"group_id": "product", "alternatives": ["P(A∩B)=P(A)P(B)", "交事件概率等于各自概率之积"]},
    ]},
    "s2-task-009": {"method": "numeric", "reference_answer": "10/3"},
    "s2-task-010": {"method": "review", "reference_answer": "原假设为真时误拒绝概率的控制上限。", "concept_groups": [
        {"group_id": "null-true", "alternatives": ["原假设 H0 为真", "原假设H₀为真", "H0 实际为真"]},
        {"group_id": "false-rejection", "alternatives": ["错误地拒绝 H0", "错误拒绝", "误拒绝"]},
        {"group_id": "upper-bound", "alternatives": ["最大概率", "控制上限", "控制界限", "≤α"]},
    ]},
}


def _verification(task_id: str) -> dict[str, Any]:
    base = STAGE2_VERIFICATION[task_id]
    return {
        "method": base["method"],
        "reference_answer": base["reference_answer"],
        "allowed_equivalent_forms": [],
        "concept_groups": base.get("concept_groups", []),
        "allowed_symbols": base.get("allowed_symbols", []),
        "tolerance": "0",
    }


def _rule_label(result: Any, stage2_answer_passed: bool | None) -> dict[str, Any]:
    """第一次审计只使用显式规则，不读取第二次复核结论。"""
    if result.answer_passed is True:
        mathematical_status = "correct"
        # v2 可以通过而旧评测失败时，第一遍规则已经足以定位为旧评测器问题。
        failure_origin = "evaluator" if stage2_answer_passed is False else "none"
    elif result.answer_passed is False:
        mathematical_status = "incorrect"
        failure_origin = "model"
    else:
        mathematical_status = "uncertain"
        failure_origin = "evaluator" if stage2_answer_passed is False else "none"
    return {
        "mathematical_status": mathematical_status,
        "surface_status": result.surface_status,
        "failure_origin": failure_origin,
        "automatic_status": result.automatic_status,
        "evidence": result.evidence,
    }


def run_reaudit() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tasks = {row["id"]: row for row in (json.loads(line) for line in TASK_PATH.read_text(encoding="utf-8").splitlines() if line.strip())}
    results = [json.loads(line) for line in RESULT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    independent = {
        (row["task_id"], row["variant"]): row["audit_pass_2"]
        for row in (json.loads(line) for line in AUDIT_PATH.read_text(encoding="utf-8").splitlines() if line.strip())
    }
    records: list[dict[str, Any]] = []
    for row in results:
        payload = row.get("parsed_response")
        task = {**tasks[row["task_id"]], "verification": _verification(row["task_id"])}
        v2 = evaluate_payload_v2(
            task,
            payload,
            structure_passed=bool(row["evaluation"]["structure_passed"]),
            variant=row["variant"],
            allowed_source_ids=row.get("allowed_source_ids", []),
        )
        pass_1 = _rule_label(v2, row["evaluation"]["answer_passed"])
        pass_2 = independent[(row["task_id"], row["variant"])]
        conflict_fields = [
            field for field in ("mathematical_status", "failure_origin")
            if pass_1.get(field) != pass_2.get(field)
        ]
        # 对 explanation/review 任务，显式规则不能判断数学正确性；第二次独立复核给出
        # 最终人工状态。对于确定性任务，冲突本身就是评测器能力边界的证据。
        final = {
            "mathematical_status": pass_2["mathematical_status"],
            "surface_status": pass_1["surface_status"],
            "failure_origin": pass_2["failure_origin"],
            "citation_support_status": pass_2["citation_support_status"],
        }
        records.append({
            "task_id": row["task_id"],
            "topic": row["topic"],
            "variant": row["variant"],
            "question": row["question"],
            "answer": payload.get("final_answer") if payload else None,
            "stage2_automatic_passed": row["evaluation"]["answer_passed"],
            "audit_pass_1": pass_1,
            "audit_pass_2": pass_2,
            "audit_conflict": bool(conflict_fields),
            "conflict_fields": conflict_fields,
            "final_audit": final,
        })

    by_variant: dict[str, Any] = {}
    for variant in ("baseline", "retrieval"):
        subset = [record for record in records if record["variant"] == variant]
        by_variant[variant] = {
            "count": len(subset),
            "mathematical_status": dict(sorted(Counter(record["final_audit"]["mathematical_status"] for record in subset).items())),
            "surface_status": dict(sorted(Counter(record["final_audit"]["surface_status"] for record in subset).items())),
            "failure_origin": dict(sorted(Counter(record["final_audit"]["failure_origin"] for record in subset).items())),
            "citation_support_status": dict(sorted(Counter(record["final_audit"]["citation_support_status"] for record in subset).items())),
            "audit_conflict_count": sum(record["audit_conflict"] for record in subset),
        }
    summary = {
        "title": "阶段二 20 条真实回答的阶段三分层再审计",
        "record_count": len(records),
        "audit_design": "第一遍使用评测器 v2 显式规则；第二遍读取独立保存的数学与引用复核；冲突逐项保留。",
        "variants": by_variant,
        "overall": {
            "mathematically_correct": sum(record["final_audit"]["mathematical_status"] == "correct" for record in records),
            "mathematically_incorrect": sum(record["final_audit"]["mathematical_status"] == "incorrect" for record in records),
            "evaluator_origin_failures": sum(record["final_audit"]["failure_origin"] == "evaluator" for record in records),
            "model_origin_failures": sum(record["final_audit"]["failure_origin"] == "model" for record in records),
            "audit_conflicts": sum(record["audit_conflict"] for record in records),
        },
        "scope_note": "引用支持复核只判断所引片段是否支持回答中的核心结论；没有对长篇解释的证明严谨性做完整同行评议。",
    }
    return records, summary


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# 阶段二真实结果的阶段三分层再审计",
        "",
        "我把阶段二原先混在一起的字符串失败、数学错误和引用支持情况拆开重新检查。第一遍只运行显式规则；第二遍使用独立保存的逐题复核，冲突没有被覆盖。",
        "",
        f"- 真实回答：{summary['record_count']} 条",
        f"- 数学正确：{summary['overall']['mathematically_correct']} 条",
        f"- 数学错误：{summary['overall']['mathematically_incorrect']} 条",
        f"- 原判失败中归因于评测器：{summary['overall']['evaluator_origin_failures']} 条",
        f"- 归因于模型：{summary['overall']['model_origin_failures']} 条",
        f"- 两遍审计冲突：{summary['overall']['audit_conflicts']} 条（全部保留在 JSONL）",
        "",
        "| 变体 | 数学状态 | 表面状态 | 失败来源 | 引用支持 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for variant, stats in summary["variants"].items():
        lines.append(
            f"| {variant} | `{json.dumps(stats['mathematical_status'], ensure_ascii=False)}` | "
            f"`{json.dumps(stats['surface_status'], ensure_ascii=False)}` | "
            f"`{json.dumps(stats['failure_origin'], ensure_ascii=False)}` | "
            f"`{json.dumps(stats['citation_support_status'], ensure_ascii=False)}` |"
        )
    lines.extend([
        "",
        "最关键的变化是：旧评测器报告的 10 条精确答案失败中，多数其实是标点、答案前缀或推导文本导致的表面不匹配。真正明确的模型数学错误只有 baseline 硬币题，它把题意额外重复了一次并得到 1/16。",
        "",
        "解释题的自动概念覆盖仍不等于证明严谨性。第二遍复核给出的数学状态用于本次小样本审计，不能外推为通用评测能力。",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    records, summary = run_reaudit()
    OUTPUT_JSONL.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records), encoding="utf-8", newline="\n")
    OUTPUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    OUTPUT_MARKDOWN.write_text(render_markdown(summary), encoding="utf-8", newline="\n")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

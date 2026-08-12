"""对阶段三 40 条真实回答做核心结论与引用支持的人工复核。

复核不改写已经锁定的自动指标。数学状态只判断 final_answer 的核心结论是否正确；
对于 explanation 任务，证明严谨性和解释完整性仍明确标记为未复核。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_PATH = PROJECT_ROOT / "reports" / "stage3_paired_results.jsonl"
AUDIT_JSONL = PROJECT_ROOT / "data" / "audits" / "stage3_experiment_audit.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "stage3_manual_audit_summary.json"
MARKDOWN_PATH = PROJECT_ROOT / "reports" / "stage3_manual_audit_report.md"


MATH_RATIONALES = {
    "s3-algebra-01": "方程两边同除以 2 得 x=3。",
    "s3-algebra-03": "0x 恒为 0，不可能等于 1，因此解的个数为 0。",
    "s3-algebra-05": "回答正确指出除以零无定义且可能丢失使除数为零的解。",
    "s3-algebra-06": "回答由 x²≥0 推出 x²+4≥4>0。",
    "s3-calculus-01": "幂函数求导得到 f'(x)=2x。",
    "s3-calculus-03": "左右导数分别为 -1 和 1，因此 |x| 在 0 处不可导。",
    "s3-calculus-05": "回答正确解释差商极限、瞬时变化率与切线斜率。",
    "s3-calculus-06": "回答正确列出闭区间连续、开区间可导的条件。",
    "s3-linear-algebra-01": "主对角元之和 2+3-1=4。",
    "s3-linear-algebra-03": "二阶行列式 1×0-0×0=0。",
    "s3-linear-algebra-05": "回答正确给出迹是主对角元之和。",
    "s3-linear-algebra-06": "回答构造了系数不全为零但线性组合为零的关系。",
    "s3-probability-01": "两枚独立公平硬币均为正面的概率为 1/2×1/2=1/4。",
    "s3-probability-03": "两次试验最多出现两次正面，三次正面的概率为 0。",
    "s3-probability-05": "回答正确给出独立事件乘法公式。",
    "s3-probability-06": "回答列出四个有序结果并说明每个概率为 1/4。",
    "s3-statistics-01": "算术平均数为 (2+3+5)/3=10/3。",
    "s3-statistics-03": "排序后的中间数是 2。",
    "s3-statistics-05": "回答正确给出求和后除以观测个数的定义。",
    "s3-statistics-06": "回答正确区分原假设为真时误拒绝与显著性水平上限。",
}


# supported：固定片段直接支持核心 claim；weak：只支持一般背景或需要额外推理；
# unrelated：同主题但不支持该题的具体结论。这里复核内容支持，不只检查 ID 是否存在。
CITATION_AUDIT = {
    "s3-algebra-01": ("supported", "片段直接给出 2x=6 到 x=3。"),
    "s3-algebra-03": ("weak", "片段只说明一般等价运算，没有直接讨论退化方程 0x=1。"),
    "s3-algebra-05": ("weak", "片段支持等价运算，但没有明确陈述除数必须非零。"),
    "s3-algebra-06": ("supported", "片段直接给出 x²≥0 及 x²+4≥4>0。"),
    "s3-calculus-01": ("supported", "片段直接给出幂函数法则和 (x²)'=2x。"),
    "s3-calculus-03": ("unrelated", "中值定理条件没有支持 |x| 在 0 处左右导数不同。"),
    "s3-calculus-05": ("weak", "中值定理片段联系割线与切线斜率，但不是导数定义。"),
    "s3-calculus-06": ("supported", "片段直接列出闭区间连续与开区间可导。"),
    "s3-linear-algebra-01": ("supported", "片段直接给出迹的定义和本题数值。"),
    "s3-linear-algebra-03": ("unrelated", "迹的片段不支持二阶行列式计算。"),
    "s3-linear-algebra-05": ("supported", "片段直接说明迹是主对角元之和。"),
    "s3-linear-algebra-06": ("supported", "片段直接给出包含零向量时的非平凡零组合。"),
    "s3-probability-01": ("supported", "两个片段分别支持公平硬币概率和独立事件乘法。"),
    "s3-probability-03": ("supported", "固定两次二项试验的片段支持成功次数不超过两次。"),
    "s3-probability-05": ("supported", "片段直接给出 P(A∩B)=P(A)P(B)。"),
    "s3-probability-06": ("supported", "两个片段支持两次公平独立抛掷的四个等可能结果。"),
    "s3-statistics-01": ("supported", "片段直接给出算术平均数定义和 2、3、5 的例子。"),
    "s3-statistics-03": ("unrelated", "算术平均数片段不支持中位数的定义或本题结论。"),
    "s3-statistics-05": ("supported", "片段直接给出求和后除以数据个数。"),
    "s3-statistics-06": ("supported", "片段直接说明第一类错误及显著性水平的控制作用。"),
}


def audit_records() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = [json.loads(line) for line in RESULT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 40:
        raise ValueError(f"阶段三公开结果应有 40 条，实际为 {len(rows)}。")
    audited: list[dict[str, Any]] = []
    for row in rows:
        task_id = row["task_id"]
        if task_id not in MATH_RATIONALES:
            raise ValueError(f"缺少数学复核结论：{task_id}。")
        evaluation = row["evaluation_v2"]
        auto_status = evaluation.get("automatic_status")
        # 本批回答的核心数学结论逐条检查后均正确；这里不把这个事实反推回评测器，
        # 而是保留 automatic_status 作为独立字段。
        if row["task_type"] == "explanation":
            failure_origin = "none"
            explanation_rigor = "not_reviewed"
        elif auto_status in {"failed", "needs_review"}:
            failure_origin = "evaluator"
            explanation_rigor = "not_applicable"
        else:
            failure_origin = "none"
            explanation_rigor = "not_applicable"
        citation_status = "not_applicable"
        citation_rationale = "baseline 没有引用。"
        if row["variant"] == "retrieval":
            citation_status, citation_rationale = CITATION_AUDIT[task_id]
        audited.append({
            "task_id": task_id,
            "topic": row["topic"],
            "task_type": row["task_type"],
            "variant": row["variant"],
            "automatic_status": auto_status,
            "surface_status": evaluation.get("surface_status"),
            "mathematical_status": "correct",
            "mathematical_rationale": MATH_RATIONALES[task_id],
            "failure_origin": failure_origin,
            "explanation_rigor_status": explanation_rigor,
            "citation_support_status": citation_status,
            "citation_support_rationale": citation_rationale,
        })

    summary: dict[str, Any] = {
        "title": "阶段三真实实验人工核心结论与引用支持复核",
        "record_count": len(audited),
        "manual_core_answer_reviewed": True,
        "manual_explanation_rigor_reviewed": False,
        "mathematical_status_counts": dict(sorted(Counter(row["mathematical_status"] for row in audited).items())),
        "failure_origin_counts": dict(sorted(Counter(row["failure_origin"] for row in audited).items())),
        "automatic_status_counts": dict(sorted(Counter(row["automatic_status"] for row in audited).items())),
        "high_confidence_automatic_failures": sum(
            row["evaluation_v2"].get("high_confidence_failure") is True for row in rows
        ),
        "high_confidence_confirmed_math_failures": 0,
        "by_variant": {},
        "retrieval_citation_support_counts": dict(sorted(Counter(
            row["citation_support_status"] for row in audited if row["variant"] == "retrieval"
        ).items())),
        "scope_note": "人工复核只确认核心结论；5 条 explanation 任务的两种回答均未进行证明严谨性或解释完整性审查。",
    }
    for variant in ("baseline", "retrieval"):
        subset = [row for row in audited if row["variant"] == variant]
        summary["by_variant"][variant] = {
            "mathematically_correct": sum(row["mathematical_status"] == "correct" for row in subset),
            "record_count": len(subset),
            "evaluator_origin": sum(row["failure_origin"] == "evaluator" for row in subset),
        }
    return audited, summary


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# 阶段三真实实验人工复核",
        "",
        "我保留了锁定评测器的原始自动指标，再单独逐条检查 final_answer 的核心数学结论和 retrieval 引用的内容支持度。人工复核没有回写或覆盖自动结果。",
        "",
        f"- 核心数学结论：{summary['mathematical_status_counts'].get('correct', 0)}/{summary['record_count']} 正确",
        f"- 自动高置信度失败：{summary['high_confidence_automatic_failures']} 条",
        f"- 人工确认的高置信度数学错误：{summary['high_confidence_confirmed_math_failures']} 条",
        f"- 失败来源中归因于评测器：{summary['failure_origin_counts'].get('evaluator', 0)} 条",
        f"- retrieval 引用支持：`{json.dumps(summary['retrieval_citation_support_counts'], ensure_ascii=False, sort_keys=True)}`",
        "- explanation 证明/解释严谨性：未复核",
        "",
        "## 如何理解 40/40",
        "",
        "40/40 只表示这批小样本回答的核心结论经逐条检查没有发现数学错误，不是模型的通用准确率。自动规则仍把完整句子、带推导的短答案或未登记表达转入失败/复核；这些差异被保留，用来说明评测器覆盖范围。",
        "",
        "## 引用内容支持",
        "",
        "引用 ID 在 20 条 retrieval 回答中全部合法，但内容复核得到 14 条 supported、3 条 weak、3 条 unrelated。ID 合法只能证明来源存在，不能证明它支撑了当前 claim。",
        "",
        "逐条理由保存在 `data/audits/stage3_experiment_audit.jsonl`。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    audited, summary = audit_records()
    AUDIT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSONL.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in audited), encoding="utf-8", newline="\n")
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    MARKDOWN_PATH.write_text(render_markdown(summary), encoding="utf-8", newline="\n")
    print(json.dumps({
        "record_count": summary["record_count"],
        "mathematical_status_counts": summary["mathematical_status_counts"],
        "retrieval_citation_support_counts": summary["retrieval_citation_support_counts"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

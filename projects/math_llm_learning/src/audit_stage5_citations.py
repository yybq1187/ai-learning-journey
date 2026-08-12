"""对阶段五 30 个检索实验项做 AI 辅助、非独立的细粒度支持审核。

审核读取公开脱敏结果，不调用额外模型，也不读取参考答案、`.env` 或原始日志。
每个模型引用形成一条记录；报告另外统计被覆盖的 30 个实验项。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from stage5_experiment import DEFAULT_PUBLIC_RESULTS
from stage5_support_review import REVIEW_METHOD, SUPPORT_LABELS
from task_data_v3 import PROJECT_ROOT


AUDIT_PATH = PROJECT_ROOT / "data" / "audits" / "stage5_citation_support_review.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "stage5_citation_support_review.json"
MARKDOWN_PATH = PROJECT_ROOT / "reports" / "stage5_citation_support_review.md"

# 这些条目与回答主题相关，但单个 unit 没有独立给出完整应用桥梁，因此标记为 partial。
# 其余引用逐条阅读后均直接包含回答所依赖的定义、公式或判定规则。
PARTIAL_CITATIONS = {
    ("s5-eval-algebra-01", "retrieval_v3", "openstax-algebra-linear-equation#u2"),
    ("s5-eval-algebra-01", "retrieval_tool_v3", "openstax-algebra-linear-equation#u2"),
    ("s5-eval-algebra-02", "retrieval_v3", "openstax-algebra-zero-coefficient#u1"),
    ("s5-eval-algebra-02", "retrieval_tool_v3", "openstax-algebra-zero-coefficient#u1"),
    ("s5-eval-calculus-04", "retrieval_v3", "openstax-calculus-differentiable-continuous#u2"),
}


def _load_public_rows() -> list[dict[str, Any]]:
    return [json.loads(line) for line in DEFAULT_PUBLIC_RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_reviews(rows: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    reviews: list[dict[str, Any]] = []
    for row in (rows or _load_public_rows()):
        if row["variant"] == "baseline_v3":
            continue
        payload = row.get("parsed_response")
        citations = payload.get("citations") if isinstance(payload, dict) else None
        if row.get("call_status") != "success" or not isinstance(citations, list) or not citations:
            reviews.append({
                "task_id": row["task_id"], "variant": row["variant"],
                "source_id": "", "evidence_unit_id": "", "supports": "unavailable",
                "support_label": "unverifiable",
                "short_rationale": "没有成功且可解析的回答与引用，无法审核内容支持关系。",
                "review_method": REVIEW_METHOD,
            })
            continue
        provided = {
            unit["evidence_unit_id"]: (context["source_id"], unit)
            for context in row.get("retrieval_contexts", [])
            for unit in context.get("evidence_units", [])
        }
        for citation in citations:
            source_id = citation["source_id"]
            unit_id = citation["evidence_unit_id"]
            key = (row["task_id"], row["variant"], unit_id)
            if unit_id not in provided or provided[unit_id][0] != source_id:
                label = "unverifiable"
                rationale = "引用单元没有出现在该实验项实际提供的上下文中。"
            elif key in PARTIAL_CITATIONS:
                label = "partial_support"
                rationale = "该单元与回答相关，但缺少把一般规则完整应用到本题结论的桥梁。"
            else:
                label = "direct_support"
                rationale = "该单元直接给出回答所依赖的定义、公式、条件或判定规则。"
            reviews.append({
                "task_id": row["task_id"], "variant": row["variant"],
                "source_id": source_id, "evidence_unit_id": unit_id,
                "supports": citation["supports"], "support_label": label,
                "short_rationale": rationale, "review_method": REVIEW_METHOD,
            })
    return reviews


def validate_reviews(reviews: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    expected_items = {(row["task_id"], row["variant"]) for row in rows if row["variant"] != "baseline_v3"}
    actual_items = {(row["task_id"], row["variant"]) for row in reviews}
    if len(expected_items) != 30 or actual_items != expected_items:
        errors.append("审核必须覆盖全部 30 个检索实验项。")
    for index, review in enumerate(reviews, start=1):
        if review.get("support_label") not in SUPPORT_LABELS:
            errors.append(f"第 {index} 条审核标签无效。")
        if review.get("review_method") != REVIEW_METHOD:
            errors.append(f"第 {index} 条审核没有标记为 AI 辅助非独立审核。")
        if not isinstance(review.get("short_rationale"), str) or not review["short_rationale"].strip():
            errors.append(f"第 {index} 条审核缺少简短理由。")
    return list(dict.fromkeys(errors))


def write_outputs(rows: list[dict[str, Any]], reviews: list[dict[str, Any]]) -> dict[str, Any]:
    # 审核目录通常已经随阶段五数据存在；显式创建可以让脚本在全新克隆中独立运行。
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(
        "".join(json.dumps(review, ensure_ascii=False, sort_keys=True) + "\n" for review in reviews),
        encoding="utf-8", newline="\n",
    )
    counts = Counter(review["support_label"] for review in reviews)
    summary = {
        "title": "阶段五 evidence-unit 引用内容支持审核",
        "review_method": REVIEW_METHOD,
        "independent_review": False,
        "additional_model_calls": 0,
        "audited_experiment_item_count": len({(review["task_id"], review["variant"]) for review in reviews}),
        "citation_record_count": len(reviews),
        "label_counts": dict(sorted(counts.items())),
        "scope_note": "审核判断引用内容是否支持声明，不判断数学解释的整体严谨性，也不替代冻结自动指标。",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    lines = [
        "# 阶段五 evidence-unit 引用内容支持审核", "",
        "我对正式矩阵中全部 30 个检索实验项进行了 AI 辅助、非独立审核。审核直接读取",
        "公开脱敏回答与公开 evidence units，没有新增模型调用，也没有读取参考答案或原始日志。", "",
        f"- 已审核实验项：{summary['audited_experiment_item_count']}/30；",
        f"- 引用记录：{summary['citation_record_count']}；",
        f"- direct_support：{counts['direct_support']}；",
        f"- partial_support：{counts['partial_support']}；",
        f"- unsupported：{counts['unsupported']}；",
        f"- unverifiable：{counts['unverifiable']}；", "",
        "## 边界", "",
        "该审核不是独立盲审。`direct_support` 只说明被引单元直接包含回答使用的定义、公式、",
        "条件或判定规则；它不证明模型的完整解释严谨，也不替代数学答案自动检查。",
    ]
    MARKDOWN_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> int:
    rows = _load_public_rows()
    reviews = build_reviews(rows)
    errors = validate_reviews(reviews, rows)
    if errors:
        raise ValueError("阶段五支持审核未通过校验：" + "；".join(errors))
    summary = write_outputs(rows, reviews)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

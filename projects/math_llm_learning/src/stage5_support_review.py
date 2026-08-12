"""阶段五细粒度引用内容支持审核的数据契约。

自动引用检查只能确认 ID 与检索上下文的关系。正式实验完成后，我会按本模块的固定
四级 rubric 对 30 个检索变体逐条做 AI 辅助、非独立审核；审核不能改写冻结指标。
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable


SUPPORT_LABELS = {"direct_support", "partial_support", "unsupported", "unverifiable"}
REVIEW_METHOD = "ai_assisted_non_independent"
REQUIRED_FIELDS = {
    "task_id", "variant", "source_id", "evidence_unit_id", "supports",
    "support_label", "short_rationale", "review_method",
}


def validate_support_reviews(
    records: Iterable[dict[str, Any]],
    *,
    expected_experiment_keys: Iterable[tuple[str, str]] | None = None,
) -> list[str]:
    """验证审核记录字段、标签和 30 个检索实验项覆盖，不判断审核结论本身。"""
    rows = list(records)
    errors: list[str] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or set(row) != REQUIRED_FIELDS:
            errors.append(f"第 {index} 条支持审核字段不完整或含未知字段。")
            continue
        if row["variant"] not in {"retrieval_v3", "retrieval_tool_v3"}:
            errors.append(f"第 {index} 条支持审核的 variant 无效。")
        if row["support_label"] not in SUPPORT_LABELS:
            errors.append(f"第 {index} 条支持审核的标签无效。")
        if row["review_method"] != REVIEW_METHOD:
            errors.append(f"第 {index} 条审核必须标记为 AI 辅助非独立审核。")
        for field in ("task_id", "supports", "support_label", "short_rationale", "review_method"):
            if not isinstance(row[field], str) or not row[field].strip():
                errors.append(f"第 {index} 条审核的 {field} 不能为空。")
        if row["support_label"] != "unverifiable":
            for field in ("source_id", "evidence_unit_id"):
                if not isinstance(row[field], str) or not row[field].strip():
                    errors.append(f"第 {index} 条可审核记录必须包含 {field}。")
    if expected_experiment_keys is not None:
        expected = set(expected_experiment_keys)
        actual = {(row.get("task_id"), row.get("variant")) for row in rows}
        if actual != expected:
            errors.append("支持审核必须恰好覆盖正式矩阵中的 30 个检索实验项。")
        counts = Counter((row.get("task_id"), row.get("variant")) for row in rows)
        if any(count != 1 for count in counts.values()):
            errors.append("每个检索实验项必须恰好有一条汇总审核记录。")
    return list(dict.fromkeys(errors))

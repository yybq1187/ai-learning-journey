"""收紧阶段五公开结果的概念组脱敏边界。

冻结评测会在本地记录命中/缺失的概念组 ID。公开逐题结果不需要这些内部 ID；本脚本
只删除两个数组并补充脱敏元数据，不修改任何冻结状态、通过/失败结论或汇总分母。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from task_data_v3 import load_and_validate_tasks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "reports" / "stage5_robust_results.jsonl"
SUMMARY = PROJECT_ROOT / "reports" / "stage5_robust_summary.json"
REMOVED_KEYS = {"matched_concept_groups", "missing_concept_groups"}


def sanitize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for row in rows:
        public_row = dict(row)
        evaluation = dict(public_row.get("evaluation") or {})
        for key in REMOVED_KEYS:
            evaluation.pop(key, None)
        public_row["evaluation"] = evaluation
        sanitized.append(public_row)
    return sanitized


def source_level_recall_at_3(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """按冻结 Top-3 与冻结 expected source 的交集计算真正的 source-level Recall。"""

    validation = load_and_validate_tasks()
    if validation.errors:
        raise ValueError("阶段五任务没有通过校验。")
    expected_by_task = {
        task["task_id"]: set(task["expected_source_ids"])
        for task in validation.records
        if task["split"] == "protocol_sealed_evaluation"
    }
    retrieval_rows = [row for row in rows if row.get("variant") == "retrieval_v3"]
    hits = 0
    for row in retrieval_rows:
        retrieved = {context["source_id"] for context in row.get("retrieval_contexts", [])}
        hits += bool(retrieved.intersection(expected_by_task[row["task_id"]]))
    denominator = len(retrieval_rows)
    return {
        "numerator": hits,
        "denominator": denominator,
        "ratio": hits / denominator if denominator else 0.0,
        "calculation": "retrieval_v3 Top-3 source 与冻结 expected_source_ids 是否有交集",
        "created_after_result_inspection": True,
        "replaces_frozen_model_metrics": False,
    }


def main() -> int:
    rows = [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    sanitized = sanitize_rows(rows)
    RESULTS.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in sanitized),
        encoding="utf-8", newline="\n",
    )
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    summary["source_level_retrieval_recall_at_3"] = source_level_recall_at_3(sanitized)
    summary["historical_retrieval_field_note"] = (
        "原 retrieval_recall_at_3 字段实现统计 citation_expected_relevant；本次恰好同为 18/20。"
        "source_level_retrieval_recall_at_3 才按冻结 BM25 Top-3 上下文计算。"
    )
    summary.setdefault("public_sanitization", {}).update({
        "concept_group_definitions_included": False,
        "concept_group_ids_included": False,
    })
    SUMMARY.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(json.dumps({
        "record_count": len(sanitized),
        "removed_keys": sorted(REMOVED_KEYS),
        "frozen_metrics_changed": False,
        "source_level_retrieval_recall_at_3": summary["source_level_retrieval_recall_at_3"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

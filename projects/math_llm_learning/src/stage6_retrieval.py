"""阶段六复用阶段五固定语料的 BM25 上下文与冻结前覆盖检查。"""

from __future__ import annotations

import json
from typing import Any

from retrieval import BM25_B, BM25_K1
from stage5_evidence import retrieve_with_evidence
from stage5_retrieval import load_stage5_retrieval_components
from task_data_v4 import PROJECT_ROOT, load_and_validate_tasks_v4


TOP_K = 3
JSON_REPORT = PROJECT_ROOT / "reports" / "stage6_retrieval_pre_freeze.json"
MARKDOWN_REPORT = PROJECT_ROOT / "reports" / "stage6_retrieval_pre_freeze.md"


def retrieve_stage6_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    index, evidence_map = load_stage5_retrieval_components()
    return retrieve_with_evidence(index, task["question"], evidence_map, TOP_K)


def evaluate_stage6_pre_freeze_retrieval() -> dict[str, Any]:
    loaded = load_and_validate_tasks_v4()
    if loaded.errors:
        raise ValueError("阶段六任务未通过校验：" + "；".join(loaded.errors))
    index, evidence_map = load_stage5_retrieval_components()
    rows: list[dict[str, Any]] = []
    for task in loaded.records:
        if task["split"] not in {"development", "calibration"}:
            continue
        contexts = retrieve_with_evidence(index, task["question"], evidence_map, TOP_K)
        retrieved = [context["source_id"] for context in contexts]
        rows.append({
            "task_id": task["task_id"], "split": task["split"], "topic": task["topic"],
            "query": task["question"], "query_equals_question": True,
            "retrieved_source_ids": retrieved,
            "provided_evidence_unit_ids": [
                unit["evidence_unit_id"] for context in contexts for unit in context["evidence_units"]
            ],
            "expected_source_ids": task["expected_source_ids"],
            "recall_at_3_hit": any(source in retrieved for source in task["expected_source_ids"]),
        })
    hits = sum(row["recall_at_3_hit"] for row in rows)
    return {
        "title": "阶段六冻结前 source 级 BM25 覆盖检查",
        "scope": "只使用 development 与 calibration；查询严格等于题面，不读取参考值、概念语法、工具参数、工具结果或预期来源。",
        "bm25": {"k1": BM25_K1, "b": BM25_B, "top_k": TOP_K},
        "task_count": len(rows),
        "recall_at_3": {"numerator": hits, "denominator": len(rows), "ratio": hits / len(rows) if rows else 0.0},
        "rows": rows,
    }


def write_stage6_retrieval_report(report: dict[str, Any]) -> None:
    JSON_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    recall = report["recall_at_3"]
    misses = [row for row in report["rows"] if not row["recall_at_3_hit"]]
    lines = [
        "# 阶段六冻结前 BM25 覆盖检查", "",
        "我复用阶段五固定的 40 个 source 和 80 个 evidence units，只在 development 与 calibration 上检查覆盖。",
        "查询严格等于题面，程序没有把参考值、概念语法、工具参数或预期来源拼入查询。", "",
        f"- 任务数：{report['task_count']}；",
        f"- Recall@3：{recall['numerator']}/{recall['denominator']}（{recall['ratio']:.1%}）；",
        "- BM25 参数保持 k1=1.5、b=0.75、top_k=3；",
        "- 每个 source 继续提供两个 evidence units。", "", "## 未命中项", "",
    ]
    lines.extend(
        [f"- `{row['task_id']}`：Top-3 为 {', '.join(row['retrieved_source_ids'])}。" for row in misses]
        or ["- 无。"]
    )
    lines.extend([
        "", "## 边界", "",
        "Recall@3 只检查预登记来源是否进入 Top-3，不判断引用内容是否支持模型结论，也不判断数学答案正确。",
        "阶段六正式 evaluation 运行后，不根据结果修改语料、分词、BM25 参数或预期来源。",
    ])
    MARKDOWN_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    report = evaluate_stage6_pre_freeze_retrieval()
    write_stage6_retrieval_report(report)
    recall = report["recall_at_3"]
    print(f"阶段六冻结前 Recall@3：{recall['numerator']}/{recall['denominator']}。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

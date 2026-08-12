"""评估阶段三受控 20 题子集的固定 BM25 Top-3 覆盖。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from retrieval import load_default_index
from stage3_experiment import load_experiment_tasks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
JSON_REPORT = PROJECT_ROOT / "reports" / "stage3_retrieval_evaluation.json"
MARKDOWN_REPORT = PROJECT_ROOT / "reports" / "stage3_retrieval_evaluation.md"


def evaluate(top_k: int = 3) -> dict[str, Any]:
    """只用题面查询；expected_source_ids 在检索完成后才参与计数。"""
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0。")
    tasks = load_experiment_tasks()
    index = load_default_index()
    details: list[dict[str, Any]] = []
    expected_total = 0
    recalled_total = 0
    hit_count = 0
    for task in tasks:
        results = index.search(task["question"], top_k)
        returned = [result.source_id for result in results]
        expected = list(task["expected_source_ids"])
        recalled = sorted(set(returned).intersection(expected))
        expected_total += len(expected)
        recalled_total += len(recalled)
        hit_count += bool(recalled)
        details.append({
            "task_id": task["id"],
            "topic": task["topic"],
            "task_type": task["task_type"],
            "question": task["question"],
            "expected_source_ids": expected,
            "recalled_source_ids": recalled,
            "hit": bool(recalled),
            "top_results": [result.to_public_dict() for result in results],
        })
    return {
        "title": "阶段三受控子集 BM25 检索诊断",
        "query_boundary": "查询只使用题目文本；reference_answer、concept_groups 和 expected_source_ids 均不进入检索。",
        "task_count": len(tasks),
        "corpus_count": len(index.records),
        "top_k": top_k,
        "bm25": {"k1": index.k1, "b": index.b},
        "task_hit_rate": hit_count / len(tasks),
        "recalled_source_count": recalled_total,
        "expected_source_count": expected_total,
        "recall_at_k": recalled_total / expected_total if expected_total else None,
        "details": details,
        "scope_note": "部分 v2 题目超出了 10 条固定教材片段的直接覆盖；命中表示词项相关，不表示数学正确或引用支持。",
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 阶段三受控子集 BM25 检索诊断",
        "",
        "我只用 20 条题目的题面查询阶段二固定的 10 条教材片段。参考答案、概念组和预期来源都没有进入查询。",
        "",
        f"- 任务命中：{sum(item['hit'] for item in report['details'])}/{report['task_count']} ({report['task_hit_rate']:.1%})",
        f"- Recall@{report['top_k']}：{report['recalled_source_count']}/{report['expected_source_count']} ({report['recall_at_k']:.1%})",
        f"- BM25：`k1={report['bm25']['k1']}`，`b={report['bm25']['b']}`",
        "",
        "| 任务 | 主题/题型 | 预期来源 | Top-3 | 命中 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in report["details"]:
        top_ids = [result["source_id"] for result in item["top_results"]]
        lines.append(
            f"| {item['task_id']} | {item['topic']} / {item['task_type']} | "
            f"`{', '.join(item['expected_source_ids'])}` | `{', '.join(top_ids)}` | {item['hit']} |"
        )
    lines.extend([
        "",
        "这个诊断不把检索命中包装成回答质量。对于超出固定片段直接范围的边界题，BM25 仍会返回三个结果；低相关结果会真实进入 retrieval 提示词，这正是配对实验需要观察的限制。",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    report = evaluate()
    JSON_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    MARKDOWN_REPORT.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    print(json.dumps({
        "task_count": report["task_count"],
        "task_hit_rate": report["task_hit_rate"],
        "recall_at_k": report["recall_at_k"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""阶段五 source 级 BM25 覆盖检查与 evidence-unit 上下文生成。"""

from __future__ import annotations

import json
from typing import Any

from corpus import load_and_validate_corpus
from retrieval import BM25_B, BM25_K1, BM25Index
from stage5_evidence import load_and_validate_evidence_units, retrieve_with_evidence, units_by_source
from task_data_v3 import PROJECT_ROOT, load_and_validate_tasks


CALIBRATION_JSON = PROJECT_ROOT / "reports" / "stage5_retrieval_pre_freeze.json"
CALIBRATION_MD = PROJECT_ROOT / "reports" / "stage5_retrieval_pre_freeze.md"
TOP_K = 3


def load_stage5_retrieval_components() -> tuple[BM25Index, dict[str, list[dict[str, str]]]]:
    corpus = load_and_validate_corpus()
    evidence = load_and_validate_evidence_units()
    if corpus.errors or evidence.errors:
        raise ValueError("语料或 evidence units 未通过校验：" + "；".join([*corpus.errors, *evidence.errors]))
    return BM25Index(corpus.records, k1=BM25_K1, b=BM25_B), units_by_source(evidence.records)


def evaluate_pre_freeze_retrieval() -> dict[str, Any]:
    tasks = load_and_validate_tasks()
    if tasks.errors:
        raise ValueError("阶段五任务未通过校验：" + "；".join(tasks.errors))
    index, evidence_map = load_stage5_retrieval_components()
    rows: list[dict[str, Any]] = []
    for task in tasks.records:
        if task["split"] not in {"development", "calibration"}:
            continue
        contexts = retrieve_with_evidence(index, task["question"], evidence_map, TOP_K)
        retrieved = [context["source_id"] for context in contexts]
        expected = task["expected_source_ids"]
        rows.append({
            "task_id": task["task_id"],
            "split": task["split"],
            "topic": task["topic"],
            "query_equals_question": True,
            "retrieved_source_ids": retrieved,
            "provided_evidence_unit_ids": [
                unit["evidence_unit_id"] for context in contexts for unit in context["evidence_units"]
            ],
            "expected_source_ids": expected,
            "recall_at_3_hit": any(source_id in retrieved for source_id in expected),
        })
    hits = sum(row["recall_at_3_hit"] for row in rows)
    return {
        "title": "阶段五冻结前 source 级 BM25 覆盖检查",
        "scope": "只使用 development 与 calibration；查询严格等于题面，不读取参考答案、概念组、工具结果或预期来源。",
        "bm25": {"k1": BM25_K1, "b": BM25_B, "top_k": TOP_K},
        "task_count": len(rows),
        "recall_at_3": {"numerator": hits, "denominator": len(rows), "ratio": hits / len(rows)},
        "rows": rows,
    }


def write_pre_freeze_report(report: dict[str, Any]) -> None:
    CALIBRATION_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    recall = report["recall_at_3"]
    misses = [row for row in report["rows"] if not row["recall_at_3_hit"]]
    lines = [
        "# 阶段五冻结前 BM25 覆盖检查", "",
        "我只在 development 与 calibration 上检查 40 条固定语料的 source 级检索覆盖。",
        "查询严格等于题面，程序没有把参考值、概念组、工具结果或预期来源拼入查询。", "",
        f"- 任务数：{report['task_count']}；",
        f"- Recall@3：{recall['numerator']}/{recall['denominator']}（{recall['ratio']:.1%}）；",
        "- 每个 Top-3 source 提供两个 evidence units，因此每次检索最多提供 6 个单元。", "",
        "## 未命中项", "",
    ]
    lines.extend(
        [f"- `{row['task_id']}`：Top-3 为 {', '.join(row['retrieved_source_ids'])}。" for row in misses]
        or ["- 无。"]
    )
    lines.extend([
        "", "## 边界", "",
        "Recall@3 只说明预登记来源是否出现在 Top-3，不说明该来源一定支持模型的具体结论，",
        "也不说明数学回答正确。正式 evaluation 运行后不再修改语料、分词或 BM25 参数。",
    ])
    CALIBRATION_MD.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    report = evaluate_pre_freeze_retrieval()
    write_pre_freeze_report(report)
    recall = report["recall_at_3"]
    print(f"阶段五冻结前 Recall@3：{recall['numerator']}/{recall['denominator']}。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

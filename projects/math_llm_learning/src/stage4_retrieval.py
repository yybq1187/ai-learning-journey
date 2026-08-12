"""冻结并评估阶段四 40 条语料的 BM25 Top-3 行为。

开发集和校准集用于确认扩展语料没有破坏原有基础概念检索；15 条固定评测题使用
单独登记的阶段四相关来源。两部分查询都只接收题面，不读取参考答案或来源标注。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from corpus import DEFAULT_CORPUS_PATHS, load_and_validate_corpus
from retrieval import BM25_B, BM25_K1, BM25Index
from stage4_workflow import FIXED_EVALUATION_NOTE, load_fixed_evaluation_tasks
from task_data_v2 import DEFAULT_DATA_PATH, load_and_validate_tasks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPECTATIONS_PATH = PROJECT_ROOT / "data" / "stage4_retrieval_expectations.json"
DEFAULT_JSON_REPORT = PROJECT_ROOT / "reports" / "stage4_retrieval_evaluation.json"
DEFAULT_MARKDOWN_REPORT = PROJECT_ROOT / "reports" / "stage4_retrieval_evaluation.md"


def _sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_stage4_expectations(
    path: Path = DEFAULT_EXPECTATIONS_PATH,
) -> dict[str, dict[str, list[str]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"development_calibration", "fixed_evaluation"}:
        raise ValueError("阶段四检索预期必须分为开发/校准与固定评测两组。")
    validation = load_and_validate_corpus()
    if validation.errors:
        raise ValueError("语料未通过校验：" + "；".join(validation.errors))
    known_ids = {record["source_id"] for record in validation.records}
    for group_name, group in raw.items():
        if not isinstance(group, dict):
            raise ValueError(f"{group_name} 必须是任务到来源列表的对象。")
        for task_id, source_ids in group.items():
            if not isinstance(source_ids, list) or not source_ids or any(
                not isinstance(source_id, str) or source_id not in known_ids for source_id in source_ids
            ):
                raise ValueError(f"{task_id} 的预期来源必须是非空且已知的 source_id 列表。")
    return raw


def _evaluate_group(
    tasks: list[dict[str, Any]],
    expectations: dict[str, list[str]],
    index: BM25Index,
    top_k: int,
) -> dict[str, Any]:
    details: list[dict[str, Any]] = []
    recalled_total = 0
    expected_total = 0
    for task in tasks:
        # 这一行是检索防泄漏的关键边界：查询只有 question。
        results = index.search(task["question"], top_k)
        result_ids = [result.source_id for result in results]
        expected_ids = expectations[task["id"]]
        recalled_ids = sorted(set(result_ids).intersection(expected_ids))
        recalled_total += len(recalled_ids)
        expected_total += len(expected_ids)
        details.append({
            "task_id": task["id"],
            "topic": task["topic"],
            "task_type": task["task_type"],
            "question": task["question"],
            "expected_source_ids": expected_ids,
            "recalled_source_ids": recalled_ids,
            "hit": bool(recalled_ids),
            "top_results": [result.to_public_dict() for result in results],
        })
    return {
        "task_count": len(tasks),
        "expected_source_count": expected_total,
        "recalled_source_count": recalled_total,
        "task_hit_count": sum(item["hit"] for item in details),
        "recall_at_k": recalled_total / expected_total if expected_total else None,
        "task_hit_rate": sum(item["hit"] for item in details) / len(details) if details else None,
        "details": details,
    }


def evaluate_stage4_retrieval(top_k: int = 3) -> dict[str, Any]:
    if top_k != 3:
        raise ValueError("阶段四冻结配置要求 top_k=3。")
    corpus = load_and_validate_corpus()
    if corpus.errors:
        raise ValueError("语料未通过校验：" + "；".join(corpus.errors))
    task_validation = load_and_validate_tasks(DEFAULT_DATA_PATH)
    if task_validation.errors:
        raise ValueError("任务未通过校验：" + "；".join(task_validation.errors))
    fixed_tasks = load_fixed_evaluation_tasks()
    expectations = load_stage4_expectations()
    development_calibration = [
        task for task in task_validation.records if task["split"] in {"development", "calibration"}
    ]
    if set(expectations["development_calibration"]) != {task["id"] for task in development_calibration}:
        raise ValueError("开发/校准检索预期必须恰好覆盖 45 条任务。")
    if set(expectations["fixed_evaluation"]) != {task["id"] for task in fixed_tasks}:
        raise ValueError("固定评测检索预期必须恰好覆盖 15 条任务。")
    index = BM25Index(corpus.records, k1=BM25_K1, b=BM25_B)
    return {
        "title": "阶段四 40 条固定语料 BM25 冻结评估",
        "query_boundary": "查询只使用 question；reference_answer、concept_groups、工具结果和 expected_source_ids 都不进入检索。",
        "corpus_count": len(corpus.records),
        "corpus_sha256": _sha256(list(DEFAULT_CORPUS_PATHS)),
        "expectations_sha256": _sha256([DEFAULT_EXPECTATIONS_PATH]),
        "bm25": {"k1": BM25_K1, "b": BM25_B, "top_k": top_k},
        "development_calibration": _evaluate_group(
            development_calibration, expectations["development_calibration"], index, top_k
        ),
        "fixed_evaluation": _evaluate_group(fixed_tasks, expectations["fixed_evaluation"], index, top_k),
        "fixed_evaluation_positioning": FIXED_EVALUATION_NOTE,
        "scope_note": "Recall@3 只衡量预登记 source_id 是否被词项检索命中，不表示资料能证明回答或模型数学正确。",
    }


def render_markdown(report: dict[str, Any]) -> str:
    development = report["development_calibration"]
    fixed = report["fixed_evaluation"]
    lines = [
        "# 阶段四 40 条固定语料 BM25 冻结评估",
        "",
        "我先在阶段三开发集与校准集上检查扩展语料，再冻结参数并查看阶段四固定评测集。两部分查询都只使用题面。",
        "",
        f"- 固定语料：{report['corpus_count']} 条；SHA-256：`{report['corpus_sha256']}`",
        f"- BM25：`k1={report['bm25']['k1']}`，`b={report['bm25']['b']}`，`top_k={report['bm25']['top_k']}`",
        f"- 开发/校准任务命中：{development['task_hit_count']}/{development['task_count']}；Recall@3：{development['recalled_source_count']}/{development['expected_source_count']} ({development['recall_at_k']:.1%})",
        f"- 固定评测任务命中：{fixed['task_hit_count']}/{fixed['task_count']}；Recall@3：{fixed['recalled_source_count']}/{fixed['expected_source_count']} ({fixed['recall_at_k']:.1%})",
        f"- 评测定位：{report['fixed_evaluation_positioning']}",
        "",
        "## 固定评测集逐题 Top-3",
        "",
        "| 任务 | 主题/题型 | 预期来源 | Top-3 | 命中 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in fixed["details"]:
        top_ids = ", ".join(result["source_id"] for result in item["top_results"])
        lines.append(
            f"| `{item['task_id']}` | {item['topic']} / {item['task_type']} | "
            f"{', '.join(item['expected_source_ids'])} | {top_ids} | {item['hit']} |"
        )
    lines.extend(["", "## 边界", "", f"- {report['query_boundary']}", f"- {report['scope_note']}", ""])
    return "\n".join(lines)


def write_reports(report: dict[str, Any]) -> None:
    DEFAULT_JSON_REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    DEFAULT_MARKDOWN_REPORT.write_text(render_markdown(report), encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="评估并冻结阶段四 40 条语料的 BM25 行为。")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = evaluate_stage4_retrieval()
    if args.write:
        write_reports(report)
    print(json.dumps({
        "corpus_count": report["corpus_count"],
        "development_calibration": report["development_calibration"]["recall_at_k"],
        "fixed_evaluation": report["fixed_evaluation"]["recall_at_k"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

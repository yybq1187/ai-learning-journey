"""从阶段一源数据生成阶段二固定任务子集。

选择规则直接写在代码中，便于我检查每一条任务从哪里来。阶段二只选 10 条题，
因为当前目标是先理解提示词、结构化输出和实验记录，而不是扩大调用数量。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parents[1]
DEFAULT_SOURCE_PATH = (
    REPOSITORY_ROOT
    / "projects"
    / "math_ai_foundations"
    / "data"
    / "sample"
    / "math_tasks_sample.jsonl"
)
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "tasks" / "math_llm_tasks.jsonl"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "task_subset_summary.json"

# 每个主题选择一条精确答案题和一条解释题，既能复用确定性检查，
# 也能观察关键词规则无法覆盖完整解释质量的边界。
SELECTED_SOURCE_IDS = (
    "math-009", "math-013",
    "math-021", "math-033",
    "math-041", "math-053",
    "math-061", "math-077",
    "math-081", "math-089",
)


def load_source_records(path: Path) -> list[dict[str, Any]]:
    """读取阶段一 UTF-8 JSONL；源文件不存在或某行不是对象时立即报错。"""
    if not path.is_file():
        raise FileNotFoundError(f"阶段一源数据不存在：{path}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"阶段一源数据第 {line_number} 行不是 JSON 对象。")
        records.append(record)
    return records


def build_subset(source_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按稳定 ID 选择任务，并把模型输入与评测信息分层保存。"""
    by_id = {record["id"]: record for record in source_records}
    missing = [task_id for task_id in SELECTED_SOURCE_IDS if task_id not in by_id]
    if missing:
        raise ValueError(f"阶段一源数据缺少选定任务：{', '.join(missing)}")

    subset: list[dict[str, Any]] = []
    for index, source_id in enumerate(SELECTED_SOURCE_IDS, start=1):
        source = by_id[source_id]
        subset.append({
            "id": f"s2-task-{index:03d}",
            "source_task_id": source_id,
            "topic": source["topic"],
            "difficulty": source["difficulty"],
            "question": source["question"],
            "source_note": "我从阶段一自编学习样例中固定选择的阶段二任务",
            "evaluation": {
                # 这些字段只在回答生成后参与评测，不能传入模型提示词。
                "reference_answer": source["reference_answer"],
                "answer_kind": source["answer_kind"],
                "required_keywords": source["required_keywords"],
            },
        })

    topic_counts = Counter(record["topic"] for record in subset)
    answer_counts = Counter(record["evaluation"]["answer_kind"] for record in subset)
    if len(subset) != 10 or set(topic_counts.values()) != {2}:
        raise ValueError("阶段二任务子集必须为五个主题各 2 条，共 10 条。")
    if answer_counts != {"exact": 5, "keyword_rubric": 5}:
        raise ValueError("阶段二任务子集必须包含 5 条精确题和 5 条解释题。")
    return subset


def write_outputs(records: list[dict[str, Any]], output_path: Path, report_path: Path) -> None:
    """写入任务 JSONL 和便于公开检查的数据分布报告。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    report = {
        "scope_note": "固定的自编学习任务子集，不是通用数学基准。",
        "task_count": len(records),
        "unique_id_count": len({record["id"] for record in records}),
        "unique_question_count": len({record["question"] for record in records}),
        "topic_counts": dict(sorted(Counter(record["topic"] for record in records).items())),
        "answer_kind_counts": dict(sorted(Counter(record["evaluation"]["answer_kind"] for record in records).items())),
        "source_task_ids": [record["source_task_id"] for record in records],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main() -> int:
    """解析可选路径，生成任务子集与公开汇总。"""
    parser = argparse.ArgumentParser(description="生成阶段二固定数学任务子集。")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()
    records = build_subset(load_source_records(args.source))
    write_outputs(records, args.output, args.report)
    print(f"已写入 {len(records)} 条阶段二任务：{args.output}")
    print(f"已写入数据契约报告：{args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


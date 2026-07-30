"""用 Pandas 分析学习样例，并生成可复现的数据报告与图表。

脚本只描述本仓库中的自编学习样例。统计结果用于练习数据分析流程，
不能据此推断真实数学任务的总体分布。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_io import DEFAULT_DATA_PATH, load_and_validate_jsonl


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports"
DIFFICULTY_ORDER = ("easy", "medium", "hard")


def _count_column(frame: pd.DataFrame, column: str, order: tuple[str, ...] | None = None) -> dict[str, int]:
    """统计一个分类字段；传入顺序时按指定顺序展示并补齐零计数。"""
    counts = frame[column].value_counts()
    if order is not None:
        counts = counts.reindex(order, fill_value=0)
    else:
        counts = counts.sort_index()
    return {str(label): int(count) for label, count in counts.items()}


def build_analysis(records: list[dict[str, str]]) -> dict[str, Any]:
    """构造可以直接写入 JSON 的数据质量与分布报告。"""
    frame = pd.DataFrame(records)
    return {
        "scope_note": "The data are self-authored learning examples, so the distributions describe this sample only.",
        "data_quality": {
            "task_count": int(len(frame)),
            "unique_id_count": int(frame["id"].nunique()),
            "missing_value_count": int(frame.isna().sum().sum()),
            "duplicate_id_count": int(frame["id"].duplicated().sum()),
            "duplicate_question_count": int(frame["question"].duplicated().sum()),
        },
        "distributions": {
            "topic": _count_column(frame, "topic"),
            "difficulty": _count_column(frame, "difficulty", DIFFICULTY_ORDER),
            "question_type": _count_column(frame, "question_type"),
            "verifier_type": _count_column(frame, "verifier_type"),
        },
    }


def save_bar_chart(counts: dict[str, int], title: str, destination: Path) -> None:
    """保存紧凑柱状图，并明确标记它只描述当前学习样例。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 4.5))
    labels = list(counts)
    values = list(counts.values())
    bars = axis.bar(labels, values, color="#4C78A8")
    axis.set_title(title)
    axis.set_xlabel("Category")
    axis.set_ylabel("Number of tasks")
    axis.set_ylim(0, max(values, default=0) + 1)
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values, strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 0.05, str(value), ha="center", va="bottom")
    figure.text(0.5, 0.01, "Self-authored learning examples; not a benchmark distribution.", ha="center", fontsize=8)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def write_analysis_artifacts(analysis: dict[str, Any], output_dir: Path, create_figures: bool = True) -> list[Path]:
    """写入分析 JSON；未跳过图表时同时生成主题和难度分布图。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    written = [output_dir / "week02_data_analysis.json"]
    written[0].write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    if create_figures:
        figure_dir = output_dir / "figures"
        topic_chart = figure_dir / "topic_distribution.png"
        difficulty_chart = figure_dir / "difficulty_distribution.png"
        save_bar_chart(analysis["distributions"]["topic"], "Learning sample: tasks by topic", topic_chart)
        save_bar_chart(analysis["distributions"]["difficulty"], "Learning sample: tasks by difficulty", difficulty_chart)
        written.extend((topic_chart, difficulty_chart))
    return written


def build_parser() -> argparse.ArgumentParser:
    """集中定义命令行参数，便于在测试或后续脚本中复用。"""
    parser = argparse.ArgumentParser(description="Analyze the Week 1 math-task learning sample with Pandas.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the validated UTF-8 JSONL file.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for the JSON report and charts.")
    parser.add_argument("--no-figures", action="store_true", help="Write only the JSON report.")
    return parser


def main() -> int:
    """先校验数据，再生成统计结果与图表。"""
    args = build_parser().parse_args()
    validation = load_and_validate_jsonl(args.data)
    if validation.errors:
        print("Validation failed; analysis was not run:")
        for error in validation.errors:
            print(f"  - {error}")
        return 1

    analysis = build_analysis(validation.records)
    written = write_analysis_artifacts(analysis, args.output_dir, create_figures=not args.no_figures)
    quality = analysis["data_quality"]
    print("Week 2 analysis completed.")
    print(f"  - validated tasks: {quality['task_count']}")
    print(f"  - missing values: {quality['missing_value_count']}")
    print(f"  - duplicate ids: {quality['duplicate_id_count']}")
    print("  - written artifacts:")
    for path in written:
        print(f"    {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

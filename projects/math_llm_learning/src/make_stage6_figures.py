"""只从阶段六公开脱敏报告生成六张图和公开结构摘要。

本模块不读取 ``.env``、``artifacts/`` 或原始模型响应。所有比例标签都显示
分子/分母；阶段五冻结指标与阶段六结果后回放使用不同颜色。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib import font_manager

from stage5_evidence import load_and_validate_evidence_units
from task_data_v4 import load_and_validate_tasks_v4


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
ARTIFACT_SUMMARY = REPORTS / "stage6_artifact_summary.json"


def _json(name: str) -> dict[str, Any]:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _rows() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (REPORTS / "stage6_results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _configure_font() -> str:
    available = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"):
        if candidate in available:
            plt.rcParams["font.sans-serif"] = [candidate, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return candidate
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return "DejaVu Sans"


def _rate(metric: dict[str, Any]) -> float:
    denominator = int(metric.get("denominator", 0))
    return int(metric.get("numerator", 0)) / denominator if denominator else 0.0


def _label(metric: dict[str, Any]) -> str:
    return f"{metric.get('numerator', 0)}/{metric.get('denominator', 0)}"


def _annotate(ax: plt.Axes, bars: Any, labels: list[str], offset: float = 0.025) -> None:
    for bar, label in zip(bars, labels):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + offset,
            label, ha="center", va="bottom", fontsize=8,
        )


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return path


def write_artifact_summary() -> Path:
    tasks = load_and_validate_tasks_v4()
    evidence = load_and_validate_evidence_units()
    if tasks.errors or evidence.errors:
        raise ValueError("阶段六任务或 evidence units 未通过校验。")
    regression = _json("stage6_evaluator_v4_regression.json")
    retrieval = _json("stage6_retrieval_pre_freeze.json")
    split_counts = Counter(task["split"] for task in tasks.records)
    split_topics: dict[str, Counter[str]] = defaultdict(Counter)
    for task in tasks.records:
        split_topics[task["split"]][task["topic"]] += 1
    evidence_topics: Counter[str] = Counter()
    for source in evidence.records:
        evidence_topics[source["topic"]] += len(source["evidence_units"])
    payload = {
        "title": "阶段六任务、统一数学值回归与冻结上下文公开摘要",
        "task_count": len(tasks.records),
        "split_counts": dict(sorted(split_counts.items())),
        "split_topic_counts": {
            split: dict(sorted(counts.items())) for split, counts in sorted(split_topics.items())
        },
        "formal_task_count": split_counts["protocol_sealed_evaluation"],
        "formal_pair_count": len({
            task["robustness_pair_id"] for task in tasks.records
            if task["split"] == "protocol_sealed_evaluation"
        }),
        "regression": {
            "case_count": regression["case_count"],
            "matched_count": regression["matched_count"],
            "model_calls": regression["model_calls"],
        },
        "pre_freeze_retrieval": {
            "task_count": retrieval["task_count"],
            "recall_at_3": retrieval["recall_at_3"],
        },
        "evidence_source_count": len(evidence.records),
        "evidence_unit_count": sum(len(source["evidence_units"]) for source in evidence.records),
        "evidence_topic_counts": dict(sorted(evidence_topics.items())),
        "boundary": "公开摘要不包含参考值、概念语法定义、工具私有契约、凭据或原始日志。",
    }
    ARTIFACT_SUMMARY.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    return ARTIFACT_SUMMARY


def build_figures() -> list[Path]:
    _configure_font()
    summary = _json("stage6_summary.json")
    replay = _json("stage5_v4_replay.json")
    rows = _rows()
    variants = ["baseline_v4", "retrieval_v4", "retrieval_tool_v4"]
    labels = ["baseline", "retrieval", "retrieval + tool"]
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    paths: list[Path] = []

    # 图 1：三种变体的调用、结构和自动决策覆盖。
    metrics = ["call_success", "structure_pass", "automatic_decision_coverage"]
    metric_labels = ["调用成功", "结构通过", "自动决策覆盖"]
    x = list(range(3))
    width = 0.24
    fig, ax = plt.subplots(figsize=(11.4, 5.3))
    for index, (metric, metric_label) in enumerate(zip(metrics, metric_labels)):
        values = [_rate(summary["variants"][variant][metric]) for variant in variants]
        ratios = [_label(summary["variants"][variant][metric]) for variant in variants]
        bars = ax.bar([position + (index - 1) * width for position in x], values, width, label=metric_label)
        _annotate(ax, bars, ratios)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("比例")
    ax.set_title("阶段六各变体的调用、结构与自动决策覆盖")
    ax.legend(loc="lower left")
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage6_variant_coverage.png"))

    # 图 2：按答案类型展示自动决定项的通过率。
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["evaluation"].get("automatic_decision_made"):
            by_type[row["answer_type"]].append(row)
    answer_types = sorted(by_type)
    type_metrics = [
        {
            "numerator": sum(row["evaluation"].get("typed_answer_passed") is True for row in by_type[answer_type]),
            "denominator": len(by_type[answer_type]),
        }
        for answer_type in answer_types
    ]
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    bars = ax.bar(answer_types, [_rate(metric) for metric in type_metrics], color="#4C78A8")
    _annotate(ax, bars, [_label(metric) for metric in type_metrics])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("自动决定项通过率")
    ax.set_title("阶段六各答案类型的冻结通过率")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage6_answer_type_pass.png"))

    # 图 3：阶段五冻结结果与 v4 结果后桥梁明显分色；阶段六桥梁是否实际触发单列显示。
    bridge_metrics = [
        replay["stage5_frozen_tool_consistency"],
        replay["v4_replay_tool_consistency"],
        summary["canonicalization_success"],
        summary["cross_representation_bridge_used"],
    ]
    bridge_labels = ["阶段五冻结\n工具一致", "阶段五 v4 回放\n结果后诊断", "阶段六确定性\n规范化成功", "阶段六实际\n桥梁触发"]
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    bars = ax.bar(
        bridge_labels, [_rate(metric) for metric in bridge_metrics],
        color=["#4C78A8", "#E45756", "#54A24B", "#72B7B2"],
    )
    _annotate(ax, bars, [_label(metric) for metric in bridge_metrics])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("比例")
    ax.set_title("Fraction/Decimal 桥梁：冻结指标与结果后回放分开报告")
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage6_cross_representation.png"))

    # 图 4：概念语法分别展示通过、失败和 abstention。
    concept_by_variant = []
    for variant in ("baseline_v4", "retrieval_v4"):
        selected = [row for row in rows if row["variant"] == variant and row["task_type"] == "concept"]
        concept_by_variant.append({
            status: {
                "numerator": sum(row["evaluation"].get("automatic_status") == status for row in selected),
                "denominator": len(selected),
            }
            for status in ("passed", "failed", "needs_review")
        })
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    x = [0, 1]
    width = 0.24
    status_labels = [("passed", "自动通过"), ("failed", "自动失败"), ("needs_review", "abstention")]
    for index, (status, status_label) in enumerate(status_labels):
        metrics_for_status = [item[status] for item in concept_by_variant]
        bars = ax.bar(
            [position + (index - 1) * width for position in x],
            [_rate(metric) for metric in metrics_for_status], width, label=status_label,
        )
        _annotate(ax, bars, [_label(metric) for metric in metrics_for_status])
    ax.set_xticks(x, ["baseline", "retrieval"])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("概念回答比例")
    ax.set_title("预注册概念语法的通过、失败与保守 abstention")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage6_concept_grammar.png"))

    # 图 5：十组 pair 展示答案一致比例和检索 Top-3 overlap。
    pair_names: list[str] = []
    answer_consistency: list[float] = []
    overlap: list[float] = []
    answer_labels: list[str] = []
    overlap_labels: list[str] = []
    for pair in summary["robustness_pairs"]:
        comparisons = pair["comparisons"]
        consistent = sum(item["pair_answer_consistent"] is True for item in comparisons)
        retrieval_values = [
            item["pair_retrieval_overlap"] for item in comparisons
            if item["pair_retrieval_overlap"] is not None
        ]
        pair_names.append(pair["topic"].replace("linear_algebra", "linear alg.") + (" D" if pair["task_type"] == "deterministic" else " C"))
        answer_consistency.append(consistent / len(comparisons))
        overlap.append(sum(retrieval_values) / len(retrieval_values) if retrieval_values else 0.0)
        answer_labels.append(f"{consistent}/{len(comparisons)}")
        overlap_labels.append(f"{sum(retrieval_values) / len(retrieval_values):.2f}" if retrieval_values else "—")
    fig, ax = plt.subplots(figsize=(14.2, 5.5))
    x = list(range(len(pair_names)))
    bars1 = ax.bar([position - 0.19 for position in x], answer_consistency, 0.38, label="答案签名一致", color="#4C78A8")
    bars2 = ax.bar([position + 0.19 for position in x], overlap, 0.38, label="检索 Top-3 平均 overlap", color="#F58518")
    _annotate(ax, bars1, answer_labels)
    _annotate(ax, bars2, overlap_labels)
    ax.set_xticks(x, pair_names, rotation=20)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("比例")
    ax.set_title("十组原题—表面变体的答案一致性与检索重叠")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage6_robustness_pairs.png"))

    # 图 6：工具、检索、timeout、token 和延迟放在三个子图中。
    tool = summary["variants"]["retrieval_tool_v4"]
    evidence_metrics = [
        tool["tool_execution_passed"], tool["tool_answer_consistent"],
        summary["retrieval_recall_at_3"],
        summary["variants"]["retrieval_v4"]["citation_unit_provided"],
    ]
    evidence_labels = ["工具执行", "回答-工具一致", "Recall@3", "unit 已提供"]
    token_totals = [summary["variants"][variant]["tokens"]["total"] for variant in variants]
    latency_minutes = [summary["variants"][variant]["latency_ms"]["total"] / 60000 for variant in variants]
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.0))
    bars = axes[0].bar(evidence_labels, [_rate(metric) for metric in evidence_metrics], color=["#54A24B", "#54A24B", "#72B7B2", "#F58518"])
    _annotate(axes[0], bars, [_label(metric) for metric in evidence_metrics])
    axes[0].set_ylim(0, 1.18)
    axes[0].set_title("工具、检索与引用机械检查")
    token_bars = axes[1].bar(labels, token_totals, color=colors)
    axes[1].set_title("总 token")
    for bar, value in zip(token_bars, token_totals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom", fontsize=7)
    latency_bars = axes[2].bar(labels, latency_minutes, color=colors)
    axes[2].set_title("累计调用延迟（分钟）\ntimeout = 0/50")
    for bar, value in zip(latency_bars, latency_minutes):
        axes[2].text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    for ax in axes:
        ax.tick_params(axis="x", rotation=14, labelsize=8)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle("阶段六工具、检索与资源分层（未配置价格）")
    paths.append(_save(fig, "stage6_tools_retrieval_resources.png"))
    return paths


def main() -> int:
    print(write_artifact_summary())
    for path in build_figures():
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

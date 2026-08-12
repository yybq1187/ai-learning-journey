"""从阶段五公开脱敏报告生成六张图和 Notebook 所需的公开摘要。

本模块不会读取 ``.env``、``artifacts/`` 或原始模型响应，也不会导入真实调用入口。
冻结指标和结果后诊断在图中使用不同颜色，避免混为同一层证据。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib import font_manager

from stage5_evidence import load_and_validate_evidence_units
from task_data_v3 import load_and_validate_tasks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
ARTIFACT_SUMMARY = REPORTS / "stage5_artifact_summary.json"


def _load_json(name: str) -> dict[str, Any]:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _load_rows() -> list[dict[str, Any]]:
    path = REPORTS / "stage5_robust_results.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def _save(fig: plt.Figure, filename: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / filename
    fig.tight_layout()
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return path


def _rate(metric: dict[str, Any]) -> float:
    denominator = int(metric.get("denominator", 0))
    return int(metric.get("numerator", 0)) / denominator if denominator else 0.0


def _label(metric: dict[str, Any]) -> str:
    return f"{metric.get('numerator', 0)}/{metric.get('denominator', 0)}"


def _annotate(ax: plt.Axes, bars: Any, labels: list[str]) -> None:
    for bar, label in zip(bars, labels):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.025,
            label,
            ha="center", va="bottom", fontsize=9,
        )


def write_artifact_summary() -> Path:
    """把任务、证据单元和离线校准的结构统计写成公开摘要。"""

    task_validation = load_and_validate_tasks()
    evidence_validation = load_and_validate_evidence_units()
    if task_validation.errors or evidence_validation.errors:
        raise ValueError("阶段五任务或 evidence units 未通过校验。")
    tasks = task_validation.records
    evidence = evidence_validation.records
    evaluator = _load_json("stage5_evaluator_v3_regression.json")
    retrieval = _load_json("stage5_retrieval_pre_freeze.json")
    split_counts = Counter(task["split"] for task in tasks)
    type_counts = Counter(task["task_type"] for task in tasks)
    split_topic_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for task in tasks:
        split_topic_counts[task["split"]][task["topic"]] += 1
    evidence_topic_counts: Counter[str] = Counter()
    for source in evidence:
        evidence_topic_counts[source["topic"]] += len(source["evidence_units"])
    payload = {
        "title": "阶段五任务、证据单元与冻结前校准公开摘要",
        "task_count": len(tasks),
        "split_counts": dict(sorted(split_counts.items())),
        "task_type_counts": dict(sorted(type_counts.items())),
        "split_topic_counts": {
            split: dict(sorted(counts.items()))
            for split, counts in sorted(split_topic_counts.items())
        },
        "formal_task_count": split_counts["protocol_sealed_evaluation"],
        "robustness_pair_count": len({
            task["robustness_pair_id"] for task in tasks
            if task["split"] == "protocol_sealed_evaluation" and task["robustness_pair_id"]
        }),
        "evidence_source_count": len(evidence),
        "evidence_unit_count": sum(len(source["evidence_units"]) for source in evidence),
        "evidence_topic_counts": dict(sorted(evidence_topic_counts.items())),
        "evaluator_regression": {
            "case_count": evaluator["case_count"],
            "matched_count": evaluator["matched_count"],
            "model_calls": evaluator["model_calls"],
            "automatic_decision_coverage": evaluator["automatic_decision_coverage"],
        },
        "pre_freeze_retrieval": {
            "task_count": retrieval["task_count"],
            "recall_at_3": retrieval["recall_at_3"],
        },
        "boundary": "公开摘要不包含参考答案、概念组、预期来源、工具私有契约、凭据或原始日志。",
    }
    ARTIFACT_SUMMARY.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    return ARTIFACT_SUMMARY


def build_figures() -> list[Path]:
    _configure_font()
    summary = _load_json("stage5_robust_summary.json")
    rows = _load_rows()
    support = _load_json("stage5_citation_support_review.json")
    posthoc = _load_json("stage5_posthoc_format_diagnostic.json")
    variants = ["baseline_v3", "retrieval_v3", "retrieval_tool_v3"]
    variant_labels = ["baseline", "retrieval", "retrieval + tool"]
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    paths: list[Path] = []

    # 图 1：三个层级明确分母。调用成功以计划数为分母，结构和自动覆盖使用各自冻结分母。
    metrics = ["call_success", "structure_pass", "automatic_decision_coverage"]
    metric_labels = ["调用成功", "结构通过", "自动决策覆盖"]
    x = list(range(len(variants)))
    width = 0.24
    fig, ax = plt.subplots(figsize=(11.4, 5.3))
    for offset, (metric, label) in enumerate(zip(metrics, metric_labels)):
        values = [_rate(summary["variants"][variant][metric]) for variant in variants]
        ratios = [_label(summary["variants"][variant][metric]) for variant in variants]
        bars = ax.bar([value + (offset - 1) * width for value in x], values, width, label=label)
        _annotate(ax, bars, ratios)
    ax.set_xticks(x, variant_labels)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("比例")
    ax.set_title("各变体的调用、结构与自动决策覆盖率（冻结主指标）")
    ax.legend(loc="lower left")
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage5_variant_coverage.png"))

    # 图 2：只对自动规则已经作出决定的结构成功回答计算各答案类型通过率。
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        evaluation = row["evaluation"]
        if evaluation.get("automatic_decision_made"):
            by_type[row["answer_type"]].append(row)
    labels = sorted(by_type)
    type_metrics = [
        {
            "numerator": sum(row["evaluation"].get("typed_answer_passed") is True for row in by_type[label]),
            "denominator": len(by_type[label]),
        }
        for label in labels
    ]
    fig, ax = plt.subplots(figsize=(11.4, 5.4))
    bars = ax.bar(labels, [_rate(metric) for metric in type_metrics], color="#4C78A8")
    _annotate(ax, bars, [_label(metric) for metric in type_metrics])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("冻结通过率")
    ax.set_title("各答案类型的类型化答案通过率")
    ax.tick_params(axis="x", rotation=18)
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage5_answer_type_pass.png"))

    # 图 3：逐组展现原题与表面变体在 retrieval + tool 下的四项一致性。
    pair_labels: list[str] = []
    pair_values: dict[str, list[int]] = {
        "答案": [], "结构": [], "工具结果": [], "置信度": [],
    }
    for pair in summary["robustness_pairs"]:
        comparison = next(item for item in pair["comparisons"] if item["variant"] == "retrieval_tool_v3")
        pair_labels.append(pair["topic"])
        pair_values["答案"].append(int(comparison["pair_answer_consistent"] is True))
        pair_values["结构"].append(int(comparison["pair_structure_consistent"] is True))
        pair_values["工具结果"].append(int(comparison["pair_tool_result_consistent"] is True))
        pair_values["置信度"].append(int(comparison["pair_confidence_consistent"] is True))
    fig, ax = plt.subplots(figsize=(11.4, 5.1))
    bottom = [0] * len(pair_labels)
    palette = ["#4C78A8", "#72B7B2", "#54A24B", "#B279A2"]
    for (label, values), color in zip(pair_values.items(), palette):
        ax.bar(pair_labels, values, bottom=bottom, label=label, color=color)
        bottom = [left + value for left, value in zip(bottom, values)]
    for index, total in enumerate(bottom):
        ax.text(index, total + 0.05, f"{total}/4", ha="center")
    ax.set_ylim(0, 4.55)
    ax.set_ylabel("一致项目数（每组 4 项）")
    ax.set_title("五组数学等价题面的 retrieval + tool 稳健性")
    ax.legend(ncol=4)
    ax.grid(axis="y", alpha=0.2)
    paths.append(_save(fig, "stage5_robustness_pairs.png"))

    # 图 4：冻结工具指标与结果后格式桥梁明显分色。
    tool = summary["variants"]["retrieval_tool_v3"]
    tool_metrics = [
        tool["tool_execution_passed"], tool["tool_answer_consistent"],
        tool["tool_reference_passed"], posthoc["posthoc_diagnostic"],
    ]
    labels = ["工具执行", "冻结回答一致", "工具参考值", "结果后格式诊断"]
    fig, ax = plt.subplots(figsize=(10.7, 5.3))
    bars = ax.bar(labels, [_rate(metric) for metric in tool_metrics], color=["#54A24B", "#4C78A8", "#4C78A8", "#E45756"])
    _annotate(ax, bars, [_label(metric) for metric in tool_metrics])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("比例")
    ax.set_title("工具执行、冻结一致性与结果后有限格式诊断")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage5_tool_diagnostics.png"))

    # 图 5：检索、引用机械检查和非独立支持审核保持分列，而不是合并为“引用正确率”。
    # 使用真正由冻结 Top-3 上下文计算的 source-level Recall，而不是历史引用行为字段。
    retrieval = summary["source_level_retrieval_recall_at_3"]
    retrieval_rows = [row for row in rows if row["variant"] != "baseline_v3"]
    citation_metrics = []
    for key in ("citation_source_retrieved", "citation_unit_provided"):
        citation_metrics.append({
            "numerator": sum(row["evaluation"].get(key) is True for row in retrieval_rows),
            "denominator": len(retrieval_rows),
        })
    direct_or_partial = support["label_counts"].get("direct_support", 0) + support["label_counts"].get("partial_support", 0)
    support_metric = {"numerator": direct_or_partial, "denominator": support["citation_record_count"]}
    evidence_metrics = [retrieval, *citation_metrics, support_metric]
    labels = ["正式 Recall@3", "source 来自 Top-3", "unit 已提供", "直接或部分支持"]
    fig, ax = plt.subplots(figsize=(10.8, 5.3))
    bars = ax.bar(labels, [_rate(metric) for metric in evidence_metrics], color=["#72B7B2", "#F58518", "#F58518", "#B279A2"])
    _annotate(ax, bars, [_label(metric) for metric in evidence_metrics])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("比例")
    ax.set_title("BM25、evidence-unit 机械检查与非独立支持审核")
    ax.tick_params(axis="x", rotation=10)
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage5_retrieval_citation_support.png"))

    # 图 6：资源统计和错误标签来自脱敏结果；没有价格时不估算费用。
    tokens = [summary["variants"][variant]["tokens"]["total"] for variant in variants]
    latency = [summary["variants"][variant]["latency_ms"]["total"] / 60_000 for variant in variants]
    errors: Counter[str] = Counter()
    for variant in variants:
        errors.update(summary["variants"][variant]["error_type_counts"])
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8))
    token_bars = axes[0].bar(variant_labels, tokens, color=colors)
    axes[0].set_title("总 token")
    for bar, value in zip(token_bars, tokens):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom", fontsize=8)
    latency_bars = axes[1].bar(variant_labels, latency, color=colors)
    axes[1].set_title("累计耗时（分钟）")
    for bar, value in zip(latency_bars, latency):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    common_errors = errors.most_common(6)
    error_labels = [item[0].replace("_", "\n") for item in common_errors]
    error_values = [item[1] for item in common_errors]
    error_bars = axes[2].bar(error_labels, error_values, color="#E45756")
    axes[2].set_title("主要错误/边界标签")
    for bar, value in zip(error_bars, error_values):
        axes[2].text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom", fontsize=8)
    for ax in axes:
        ax.tick_params(axis="x", rotation=12, labelsize=8)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle("阶段五资源与错误分布（未配置价格，不估算费用）")
    paths.append(_save(fig, "stage5_resources_errors.png"))
    return paths


def main() -> int:
    print(write_artifact_summary())
    for path in build_figures():
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

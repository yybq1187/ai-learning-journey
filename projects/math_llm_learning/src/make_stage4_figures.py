"""从阶段四公开报告生成固定图表与语料摘要。

这个模块只读取可以提交到仓库的脱敏 JSON/JSONL 与固定教材语料，
不会读取 ``.env``、本地原始日志或调用 Codex CLI。图表中的主评测与
结果后格式诊断会明确分开，避免把事后规则包装成冻结实验结果。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

from corpus import load_and_validate_corpus


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
CORPUS_SUMMARY_PATH = REPORT_DIR / "stage4_corpus_summary.json"


def _configure_chinese_font() -> str:
    """优先选择 Windows 常见中文字体，并保留可移植回退。"""

    available = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"):
        if candidate in available:
            plt.rcParams["font.sans-serif"] = [candidate, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return candidate
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return "DejaVu Sans"


def _load_json(name: str) -> dict:
    return json.loads((REPORT_DIR / name).read_text(encoding="utf-8"))


def _metric_rate(metric: dict) -> float:
    rate = metric.get("rate")
    if rate is not None:
        return float(rate)
    denominator = int(metric.get("denominator", 0))
    return int(metric.get("numerator", 0)) / denominator if denominator else 0.0


def _metric_label(metric: dict) -> str:
    return f"{metric.get('numerator', 0)}/{metric.get('denominator', 0)}"


def _save(fig: plt.Figure, filename: str) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return path


def write_corpus_summary() -> Path:
    """把 40 条固定语料的分布写成 Notebook 可直接读取的公开摘要。"""

    validation = load_and_validate_corpus()
    if validation.errors:
        raise ValueError("固定语料校验失败：" + "；".join(validation.errors))
    records = validation.records
    by_topic = Counter(record["topic"] for record in records)
    by_source = Counter(record["source_title"] for record in records)
    by_license = Counter(record["license"] for record in records)
    payload = {
        "title": "阶段四固定检索语料公开摘要",
        "record_count": len(records),
        "topic_counts": dict(sorted(by_topic.items())),
        "source_title_counts": dict(sorted(by_source.items())),
        "license_counts": dict(sorted(by_license.items())),
        "boundary": "这里只汇总固定公开语料，不包含运行时抓取、模型回答或本地实验日志。",
    }
    CORPUS_SUMMARY_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return CORPUS_SUMMARY_PATH


def _annotate_bars(ax: plt.Axes, bars, labels: list[str]) -> None:
    for bar, label in zip(bars, labels):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.025,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
        )


def build_figures() -> list[Path]:
    """生成四张阶段四公开图表并返回绝对路径。"""

    _configure_chinese_font()
    summary = _load_json("stage4_fixed_summary.json")
    retrieval = _load_json("stage4_retrieval_evaluation.json")
    posthoc = _load_json("stage4_posthoc_format_diagnostic.json")
    variants = ["baseline_v2", "retrieval_v2", "retrieval_tool_v2"]
    short_labels = ["baseline", "retrieval", "retrieval + tool"]
    colors = ["#4C78A8", "#F58518", "#54A24B"]

    # 图 1：结构通过率与冻结短答案规则并列。短答案分母只包含有自动判定的项目，
    # 因此每根柱子同时标出分子/分母，防止只看百分比造成误解。
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    positions = list(range(len(variants)))
    width = 0.34
    structure_metrics = [summary["variants"][variant]["structure_pass"] for variant in variants]
    answer_metrics = [summary["variants"][variant]["short_answer_pass"] for variant in variants]
    structure_bars = ax.bar(
        [position - width / 2 for position in positions],
        [_metric_rate(metric) for metric in structure_metrics],
        width,
        label="结构通过率",
        color="#4C78A8",
    )
    answer_bars = ax.bar(
        [position + width / 2 for position in positions],
        [_metric_rate(metric) for metric in answer_metrics],
        width,
        label="冻结短答案规则通过率（有判定项）",
        color="#E45756",
    )
    _annotate_bars(ax, structure_bars, [_metric_label(metric) for metric in structure_metrics])
    _annotate_bars(ax, answer_bars, [_metric_label(metric) for metric in answer_metrics])
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("比例")
    ax.set_title("阶段四：结构检查与冻结短答案检查必须分开")
    ax.set_xticks(positions, short_labels)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    paths = [_save(fig, "stage4_variant_metrics.png")]

    # 图 2：冻结工具一致性与结果后有限格式诊断分开显示。
    # 后者在看到回答后建立，只能解释格式误判，不能替代冻结主评测。
    posthoc_metrics = [posthoc["variants"][variant]["posthoc_equivalent"] for variant in variants]
    frozen_tool_metric = summary["variants"]["retrieval_tool_v2"]["tool_answer_consistent"]
    posthoc_tool_metric = posthoc["variants"]["retrieval_tool_v2"]["tool_posthoc_consistent"]
    labels = ["baseline\n结果后等价", "retrieval\n结果后等价", "tool\n冻结一致性", "tool\n结果后一致性"]
    metrics = [posthoc_metrics[0], posthoc_metrics[1], frozen_tool_metric, posthoc_tool_metric]
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    bars = ax.bar(labels, [_metric_rate(metric) for metric in metrics], color=[colors[0], colors[1], "#E45756", colors[2]])
    _annotate_bars(ax, bars, [_metric_label(metric) for metric in metrics])
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("比例")
    ax.set_title("5 条确定性题：冻结规则与结果后格式诊断")
    ax.text(
        0.5,
        -0.22,
        "结果后诊断不替代冻结主指标，只说明有限自然语言格式可提取出等价结果。",
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
        color="#555555",
    )
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage4_tool_format_diagnostic.png"))

    # 图 3：BM25 命中和引用 ID 检查都只是可审计的来源检查，不能替代内容支持审查。
    fixed = retrieval["fixed_evaluation"]
    development = retrieval["development_calibration"]
    retrieval_stats = summary["variants"]["retrieval_v2"]
    tool_stats = summary["variants"]["retrieval_tool_v2"]
    citation_metric_names = ["citation_present", "citation_known", "citation_retrieved", "citation_expected_relevant"]
    citation_rates = []
    citation_labels = []
    for metric_name in citation_metric_names:
        numerator = retrieval_stats[metric_name]["numerator"] + tool_stats[metric_name]["numerator"]
        denominator = retrieval_stats[metric_name]["denominator"] + tool_stats[metric_name]["denominator"]
        citation_rates.append(numerator / denominator if denominator else 0.0)
        citation_labels.append(f"{numerator}/{denominator}")
    labels = ["固定集\nRecall@3", "开发/校准\nRecall@3", "引用存在", "ID 已知", "来自 Top-3", "预登记相关"]
    rates = [fixed["recall_at_k"], development["recall_at_k"], *citation_rates]
    ratio_labels = [
        f"{fixed['recalled_source_count']}/{fixed['expected_source_count']}",
        f"{development['recalled_source_count']}/{development['expected_source_count']}",
        *citation_labels,
    ]
    fig, ax = plt.subplots(figsize=(11.2, 5.3))
    bars = ax.bar(labels, rates, color=["#72B7B2", "#B279A2", "#F58518", "#F58518", "#F58518", "#F58518"])
    _annotate_bars(ax, bars, ratio_labels)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("比例")
    ax.set_title("检索 Recall@3 与引用 ID 检查（不代表内容一定支持结论）")
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage4_retrieval_citations.png"))

    # 图 4：Codex CLI 的 token 与耗时属于本次运行记录，不等同于直接 API 成本。
    tokens = [summary["variants"][variant]["tokens"]["total"] for variant in variants]
    latency_minutes = [summary["variants"][variant]["latency_ms"]["total"] / 60_000 for variant in variants]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    token_bars = axes[0].bar(short_labels, tokens, color=colors)
    axes[0].set_title("总 token")
    axes[0].set_ylabel("token 数")
    axes[0].tick_params(axis="x", rotation=10)
    axes[0].grid(axis="y", alpha=0.25)
    for bar, value in zip(token_bars, tokens):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom", fontsize=9)
    latency_bars = axes[1].bar(short_labels, latency_minutes, color=colors)
    axes[1].set_title("累计耗时")
    axes[1].set_ylabel("分钟")
    axes[1].tick_params(axis="x", rotation=10)
    axes[1].grid(axis="y", alpha=0.25)
    for bar, value in zip(latency_bars, latency_minutes):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("阶段四真实运行资源记录（未配置价格，不估算费用）")
    paths.append(_save(fig, "stage4_token_latency.png"))
    return paths


def main() -> int:
    print(write_corpus_summary())
    for path in build_figures():
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

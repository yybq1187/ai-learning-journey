"""从公开配对实验报告生成三张可复现图表。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from experiment_reporting import DEFAULT_PUBLIC_RESULTS_PATH, DEFAULT_SUMMARY_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"


def load_public_reports(
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    results_path: Path = DEFAULT_PUBLIC_RESULTS_PATH,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """读取已脱敏的正式汇总和逐题结果。"""
    if not summary_path.is_file() or not results_path.is_file():
        raise FileNotFoundError("正式配对实验公开报告尚未生成。")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return summary, records


def _configure_chinese_font() -> None:
    """在 Windows 优先使用微软雅黑，并保留跨平台回退。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def generate_visuals(
    summary: dict[str, Any],
    records: list[dict[str, Any]],
    output_dir: Path = DEFAULT_FIGURE_DIR,
) -> list[Path]:
    """生成自动指标、错误类型和 token/延迟对照图。"""
    if len(records) != summary.get("public_record_count"):
        raise ValueError("逐题公开结果数量与汇总不一致。")
    _configure_chinese_font()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    metric_keys = [
        ("结构通过率", "structure_pass"),
        ("自动答案通过率", "automatic_answer_pass"),
        ("关键词覆盖率", "keyword_coverage"),
        ("引用 ID 合法率", "citation_id_valid"),
    ]
    variants = ["baseline", "retrieval"]
    x_positions = list(range(len(metric_keys)))
    width = 0.36
    fig, axis = plt.subplots(figsize=(9, 5.2))
    for offset, variant in ((-width / 2, "baseline"), (width / 2, "retrieval")):
        values = [summary["variants"][variant][key]["rate"] or 0 for _, key in metric_keys]
        axis.bar([x + offset for x in x_positions], values, width, label=variant)
    axis.set_xticks(x_positions, [label for label, _ in metric_keys])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("比例")
    axis.set_title("无检索与有检索的自动指标对照")
    axis.legend()
    fig.tight_layout()
    path = output_dir / "automatic_metrics_comparison.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    errors = Counter(
        error for record in records for error in (record.get("evaluation", {}).get("error_types") or [])
    )
    labels = list(errors) or ["无错误标签"]
    counts = list(errors.values()) or [0]
    fig, axis = plt.subplots(figsize=(9, max(4.5, len(labels) * 0.48)))
    axis.barh(labels, counts, color="#D97706")
    axis.set_xlabel("出现次数")
    axis.set_title("自动错误类型分布")
    axis.invert_yaxis()
    fig.tight_layout()
    path = output_dir / "error_type_distribution.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    token_totals = [summary["variants"][variant]["tokens"]["total"] for variant in variants]
    latency_totals = [summary["variants"][variant]["latency_ms"]["total"] for variant in variants]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
    axes[0].bar(variants, token_totals, color=["#2563EB", "#16A34A"])
    axes[0].set_title("总 token")
    axes[0].set_ylabel("token 数")
    axes[1].bar(variants, latency_totals, color=["#2563EB", "#16A34A"])
    axes[1].set_title("总耗时")
    axes[1].set_ylabel("毫秒")
    fig.suptitle("调用资源对照")
    fig.tight_layout()
    path = output_dir / "token_latency_comparison.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)
    return paths


def main() -> int:
    """从默认或指定公开报告生成图表。"""
    parser = argparse.ArgumentParser(description="生成阶段二配对实验图表。")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--results", type=Path, default=DEFAULT_PUBLIC_RESULTS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    args = parser.parse_args()
    try:
        summary, records = load_public_reports(args.summary, args.results)
        paths = generate_visuals(summary, records, args.output_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"无法生成图表：{exc}")
        return 1
    print(*[str(path) for path in paths], sep="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

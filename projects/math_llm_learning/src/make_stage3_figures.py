"""从公开 JSON 报告生成阶段三固定图表，不读取原始调用日志。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"


def _load(name: str) -> dict:
    return json.loads((PROJECT_ROOT / "reports" / name).read_text(encoding="utf-8"))


def _save(fig: plt.Figure, filename: str) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def build_figures() -> list[Path]:
    experiment = _load("stage3_paired_summary.json")
    audit = _load("stage3_manual_audit_summary.json")

    # 图 1：自动指标与人工核心结论并列，避免把二者混成一个准确率。
    labels = ["Structure", "Deterministic auto", "Concept auto", "Manual core"]
    baseline = [
        experiment["variants"]["baseline"]["structure_pass"]["rate"],
        experiment["variants"]["baseline"]["deterministic_pass"]["rate"],
        experiment["variants"]["baseline"]["concept_pass"]["rate"],
        audit["by_variant"]["baseline"]["mathematically_correct"] / audit["by_variant"]["baseline"]["record_count"],
    ]
    retrieval = [
        experiment["variants"]["retrieval"]["structure_pass"]["rate"],
        experiment["variants"]["retrieval"]["deterministic_pass"]["rate"],
        experiment["variants"]["retrieval"]["concept_pass"]["rate"],
        audit["by_variant"]["retrieval"]["mathematically_correct"] / audit["by_variant"]["retrieval"]["record_count"],
    ]
    positions = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 0.36
    ax.bar([x - width / 2 for x in positions], baseline, width, label="baseline", color="#4C78A8")
    ax.bar([x + width / 2 for x in positions], retrieval, width, label="retrieval", color="#F58518")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Rate")
    ax.set_title("Stage 3: automatic checks vs manual core-answer review")
    ax.set_xticks(positions, labels, rotation=12, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    paths = [_save(fig, "stage3_metric_comparison.png")]

    # 图 2：展示自动状态分布。needs_review 是明确边界，不应被隐藏在失败率中。
    public_rows = [
        json.loads(line) for line in (PROJECT_ROOT / "reports" / "stage3_paired_results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    statuses = ["passed", "failed", "needs_review"]
    counts = {
        variant: [sum(row["variant"] == variant and row["evaluation_v2"]["automatic_status"] == status for row in public_rows) for status in statuses]
        for variant in ("baseline", "retrieval")
    }
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bottom = [0, 0]
    colors = ["#54A24B", "#E45756", "#B279A2"]
    for status, color in zip(statuses, colors):
        values = [counts["baseline"][statuses.index(status)], counts["retrieval"][statuses.index(status)]]
        ax.bar(["baseline", "retrieval"], values, bottom=bottom, label=status, color=color)
        bottom = [bottom[index] + values[index] for index in range(2)]
    ax.set_ylabel("Responses")
    ax.set_title("Locked evaluator v2 outcomes (20 responses per variant)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage3_evaluator_outcomes.png"))

    # 图 3：真实 token 与耗时用两个面板展示，单位清晰且不估算价格。
    variants = ["baseline", "retrieval"]
    tokens = [experiment["variants"][variant]["tokens"]["total"] for variant in variants]
    latency_minutes = [experiment["variants"][variant]["latency_ms_total"] / 60000 for variant in variants]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    axes[0].bar(variants, tokens, color=["#4C78A8", "#F58518"])
    axes[0].set_title("Total tokens")
    axes[0].set_ylabel("Tokens")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(variants, latency_minutes, color=["#4C78A8", "#F58518"])
    axes[1].set_title("Total latency")
    axes[1].set_ylabel("Minutes")
    axes[1].grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage3_token_latency.png"))

    # 图 4：ID 合法和内容支持的差别是本阶段最重要的检索结论之一。
    support = audit["retrieval_citation_support_counts"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    support_labels = ["supported", "weak", "unrelated"]
    ax.bar(support_labels, [support.get(label, 0) for label in support_labels], color=["#54A24B", "#FFBF79", "#E45756"])
    ax.set_ylim(0, 20)
    ax.set_ylabel("Retrieval responses")
    ax.set_title("Citation content support after ID validation")
    ax.grid(axis="y", alpha=0.25)
    paths.append(_save(fig, "stage3_citation_support.png"))
    return paths


def main() -> int:
    for path in build_figures():
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

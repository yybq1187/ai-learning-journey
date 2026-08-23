"""只从阶段七公开脱敏报告生成七张图。"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from task_data_v5 import PROJECT_ROOT


FIGURE_DIR = PROJECT_ROOT / "reports" / "figures" / "stage7"


def _load() -> tuple[list[dict], dict, dict]:
    results = [json.loads(line) for line in (PROJECT_ROOT / "reports" / "stage7_results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = json.loads((PROJECT_ROOT / "reports" / "stage7_summary.json").read_text(encoding="utf-8"))
    retrieval = json.loads((PROJECT_ROOT / "reports" / "stage7_retrieval_evaluation.json").read_text(encoding="utf-8"))
    return results, summary, retrieval


def _save(name: str) -> None:
    plt.tight_layout(); plt.savefig(FIGURE_DIR / name, dpi=170, bbox_inches="tight"); plt.close()


def generate() -> list[Path]:
    rows, summary, retrieval = _load(); FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    variants = ["baseline_v5", "bm25_v5", "hybrid_v5"]
    labels = ["baseline", "BM25", "hybrid"]
    values = summary["variants"]
    plt.figure(figsize=(8, 4.5)); x = range(3)
    plt.bar([i - .22 for i in x], [values[v]["call_success"] for v in variants], width=.22, label="call")
    plt.bar(x, [values[v]["structure_passed"] for v in variants], width=.22, label="schema")
    plt.bar([i + .22 for i in x], [values[v]["answer_choice_passed"] for v in variants], width=.22, label="answer")
    plt.xticks(list(x), labels); plt.ylabel("count / 20"); plt.legend(); plt.title("Stage 7 call, structure and answer outcomes"); _save("01_variant_outcomes.png")

    by_topic = defaultdict(lambda: Counter())
    for row in rows:
        if row.get("evaluation"): by_topic[row["topic"]][row["variant"]] += int(row["evaluation"]["answer_choice_passed"])
    topics = sorted(by_topic); plt.figure(figsize=(9, 4.5));
    for j, variant in enumerate(variants): plt.bar([i + (j - 1) * .25 for i in range(len(topics))], [by_topic[t][variant] for t in topics], width=.25, label=labels[j])
    plt.xticks(range(len(topics)), topics, rotation=20); plt.ylabel("correct count"); plt.legend(); plt.title("Accuracy by topic"); _save("02_topic_accuracy.png")

    metric_names = ["recall_at_5", "mrr_at_5", "ndcg_at_5"]; plt.figure(figsize=(8, 4.5))
    for j, method in enumerate(("bm25", "dense", "hybrid")): plt.bar([i + (j - 1) * .25 for i in range(3)], [retrieval["aggregate"][method][m] for m in metric_names], width=.25, label=method)
    plt.xticks(range(3), ["Recall@5", "MRR@5", "nDCG@5"]); plt.ylim(0, 1.05); plt.legend(); plt.title("Retrieval metrics"); _save("03_retrieval_metrics.png")

    claim = json.loads((PROJECT_ROOT / "reports" / "stage7_claim_alignment.json").read_text(encoding="utf-8")); fields = list(claim["metrics"])
    plt.figure(figsize=(10, 4.8)); plt.bar(range(len(fields)), [claim["metrics"][f]["passed"] for f in fields]); plt.xticks(range(len(fields)), [f.replace("citation_", "") for f in fields], rotation=35, ha="right"); plt.ylabel(f"passed / {claim['retrieval_records']}"); plt.title("Citation chain checks"); _save("04_citation_chain.png")

    plt.figure(figsize=(8, 4.5)); plt.bar(labels, [values[v]["brier_score"] or 0 for v in variants], label="Brier"); plt.plot(labels, [values[v]["ece"] or 0 for v in variants], marker="o", color="darkred", label="ECE"); plt.ylim(0, 1); plt.legend(); plt.title("Confidence calibration"); _save("05_confidence_calibration.png")

    plt.figure(figsize=(8, 4.5)); plt.bar(labels, [values[v]["tokens"] for v in variants]); plt.ylabel("total tokens"); plt.title("Token use by variant"); _save("06_token_use.png")

    terminal = Counter(row["terminal_state"] for row in rows); plt.figure(figsize=(8, 4.5)); plt.bar(list(terminal), list(terminal.values())); plt.xticks(rotation=30, ha="right"); plt.ylabel("records"); plt.title("Terminal states"); _save("07_terminal_states.png")
    return sorted(FIGURE_DIR.glob("*.png"))


if __name__ == "__main__": print("\n".join(str(path) for path in generate()))

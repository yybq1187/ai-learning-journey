"""阶段七检索资源补充测量；不改变冻结排序或正式回答指标。"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Callable

from stage7_experiment import create_retriever
from task_data_v5 import PROJECT_ROOT, load_tasks_v5


OUTPUT = PROJECT_ROOT / "reports" / "stage7_retrieval_resource_report.json"


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values); index = min(len(ordered) - 1, round((len(ordered) - 1) * q))
    return ordered[index]


def build() -> dict:
    retriever = create_retriever(True); tasks = load_tasks_v5()
    contracts = json.loads((PROJECT_ROOT / "data" / "stage7_task_claim_contracts.json").read_text(encoding="utf-8"))
    methods: dict[str, Callable] = {"bm25": retriever.bm25, "dense": retriever.dense, "hybrid": retriever.hybrid}
    report = {"created_after_formal_calls": True, "replaces_frozen_retrieval_metrics": False,
              "task_count": len(tasks), "dense_index_ms": retriever.index_ms, "methods": {}}
    for name, search in methods.items():
        latencies = []; claim_hits = 0; overlap_values = []
        for task in tasks:
            started = time.perf_counter(); results = search(task["question"]); latencies.append((time.perf_counter() - started) * 1000)
            expected = set(contracts[task["task_id"]]["expected_claim_ids"])
            returned = {claim for row in results for unit in row["evidence_units"] for claim in unit["supported_claim_ids"]}
            claim_hits += int(bool(expected & returned))
            if name == "hybrid":
                bm25_ids = {row["source_id"] for row in retriever.bm25(task["question"])}
                overlap_values.append(len(bm25_ids & {row["source_id"] for row in results}) / 5)
        report["methods"][name] = {
            "query_latency_ms_mean": round(statistics.mean(latencies), 3),
            "query_latency_ms_p50": round(percentile(latencies, .5), 3),
            "query_latency_ms_p95": round(percentile(latencies, .95), 3),
            "expected_claim_coverage_at_5": claim_hits / len(tasks),
        }
        if overlap_values: report["methods"][name]["bm25_top5_overlap_mean"] = statistics.mean(overlap_values)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__": print(json.dumps(build(), ensure_ascii=False, indent=2))

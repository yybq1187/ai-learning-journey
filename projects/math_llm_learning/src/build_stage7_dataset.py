"""从固定 MMLU-Pro parquet 快照构建阶段七外部任务。

我只做答案无关的文本规范化。主题、题型和抽样都由下方的固定规则决定，
这样正式实验结束后不需要也不允许为了改善结果而换题。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "math_tasks_v5.jsonl"
METADATA_PATH = PROJECT_ROOT / "data" / "stage7_external_snapshot.json"
UPSTREAM_REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
UPSTREAM_SHA256 = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
UPSTREAM_FILE = "data/test-00000-of-00001.parquet"
SEED = 7072026

LINEAR_RULE = re.compile(r"vector|matrix|matrices|linear transformation|eigen|determinant|rank|basis|dimension|orthogonal|inner product|span", re.I)
CALCULUS_RULE = re.compile(r"derivative|differentiat|\bintegral\b|\blimit\b|continuous|continuity|tangent|riemann|converg|power series|gradient|mean value theorem", re.I)
PROBABILITY_RULE = re.compile(r"probability|random variable|fair coin|\bdice\b|\bdie\b|sample space|binomial|independent events?|expected value", re.I)
STATISTICS_RULE = re.compile(r"sample|survey|mean|median|standard deviation|variance|confidence interval|hypothesis|significance|correlation|regression|population|statistic|residual|percentile", re.I)
ALGEBRA_RULE = re.compile(r"equation|polynomial|factor|root|integer|ratio|proportion|divisible|algebra|group|ring|field|function", re.I)
CONCEPT_RULE = re.compile(
    r"which of the follow|statement [12]|must be true|definition|property|theorem|"
    r"best describes|is equivalent|necessary|sufficient|cannot be|false statement|true statement",
    re.I,
)
EXCLUDED = re.compile(r"\b(?:figure|diagram|pictured|shown below|following graph|following table|map above)\b", re.I)


def normalize_text(value: Any) -> str:
    """只做 NFKC、换行统一和首尾空白清理。"""
    text = unicodedata.normalize("NFKC", str(value)).replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def classify_topic(question: str, source: str) -> str | None:
    """结合上游子集与固定词项归类，避免 ``integral domain`` 等误归类。"""
    if source == "ori_mmlu-abstract_algebra":
        return "linear_algebra" if LINEAR_RULE.search(question) else "algebra"
    if source in {"scibench-diff", "scibench-calculus"}:
        return "calculus"
    if source in {"ori_mmlu-high_school_statistics", "scibench-stat"}:
        return "probability" if PROBABILITY_RULE.search(question) else "statistics"
    if PROBABILITY_RULE.search(question):
        return "probability"
    if LINEAR_RULE.search(question):
        return "linear_algebra"
    if CALCULUS_RULE.search(question):
        return "calculus"
    if STATISTICS_RULE.search(question):
        return "statistics"
    if ALGEBRA_RULE.search(question):
        return "algebra"
    return None


def eligible_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, raw in frame[frame["category"].eq("math")].iterrows():
        question = normalize_text(raw["question"])
        options = [normalize_text(item) for item in list(raw["options"])]
        answer_index = int(raw["answer_index"])
        if not 4 <= len(options) <= 10 or len(set(options)) != len(options):
            continue
        if not 0 <= answer_index < len(options) or not question or EXCLUDED.search(question):
            continue
        if "\ufffd" in question or any("\ufffd" in option for option in options):
            continue
        topic = classify_topic(question, str(raw["src"]))
        if topic is None:
            continue
        rows.append({
            "upstream_id": str(raw["question_id"]),
            "upstream_source": str(raw["src"]),
            "question": question,
            "options": options,
            "correct_option": chr(65 + answer_index),
            "topic": topic,
            "task_type": "concept" if CONCEPT_RULE.search(question) else "deterministic",
        })
    return rows


def select_balanced(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """每个主题/题型抽 6 条，再稳定分配到三个集合。"""
    rng = random.Random(SEED)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault((row["topic"], row["task_type"]), []).append(row)
    for values in buckets.values():
        values.sort(key=lambda item: int(item["upstream_id"]))
        rng.shuffle(values)
    selected: list[dict[str, Any]] = []
    split_names = ("development", "calibration", "evaluation")
    split_prefix = {"development": "dev", "calibration": "cal", "evaluation": "eval"}
    for topic in ("algebra", "calculus", "linear_algebra", "probability", "statistics"):
        for task_type in ("deterministic", "concept"):
            candidates = buckets.get((topic, task_type), [])
            if len(candidates) < 6:
                raise ValueError(f"{topic}/{task_type} 只有 {len(candidates)} 条合格外部题，无法冻结。")
            for offset, split in enumerate(split_names):
                for local_index, row in enumerate(candidates[offset * 2 : offset * 2 + 2], start=1):
                    item = dict(row)
                    kind_index = 0 if task_type == "deterministic" else 2
                    item.update({
                        "task_id": f"s7-{split_prefix[split]}-{topic}-{kind_index + local_index:02d}",
                        "split": split,
                        "answer_type": "multiple_choice",
                        "source_dataset": "TIGER-Lab/MMLU-Pro",
                        "source_revision": UPSTREAM_REVISION,
                        "license": "MIT",
                    })
                    selected.append(item)
    order = {name: index for index, name in enumerate(split_names)}
    selected.sort(key=lambda item: (order[item["split"]], item["topic"], item["task_type"], item["task_id"]))
    return selected


def validate(tasks: list[dict[str, Any]]) -> None:
    if len(tasks) != 60 or len({item["task_id"] for item in tasks}) != 60:
        raise ValueError("阶段七任务必须恰好 60 条且 ID 唯一。")
    if len({item["upstream_id"] for item in tasks}) != 60:
        raise ValueError("阶段七不能重复使用上游题目。")
    split_counts = Counter(item["split"] for item in tasks)
    if split_counts != Counter({"development": 20, "calibration": 20, "evaluation": 20}):
        raise ValueError(f"集合分布错误：{split_counts}")
    for split in split_counts:
        subset = [item for item in tasks if item["split"] == split]
        if Counter(item["topic"] for item in subset) != Counter({topic: 4 for topic in ("algebra", "calculus", "linear_algebra", "probability", "statistics")}):
            raise ValueError(f"{split} 主题分布错误。")
        if Counter(item["task_type"] for item in subset) != Counter({"deterministic": 10, "concept": 10}):
            raise ValueError(f"{split} 题型分布错误。")


def build(parquet_path: Path) -> list[dict[str, Any]]:
    digest = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    if digest != UPSTREAM_SHA256:
        raise ValueError(f"上游 parquet 哈希不一致：{digest}")
    tasks = select_balanced(eligible_rows(pd.read_parquet(parquet_path)))
    validate(tasks)
    OUTPUT_PATH.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in tasks), encoding="utf-8", newline="\n")
    metadata = {
        "dataset": "TIGER-Lab/MMLU-Pro", "revision": UPSTREAM_REVISION,
        "upstream_file": UPSTREAM_FILE, "upstream_sha256": UPSTREAM_SHA256,
        "license": "MIT", "selection_seed": SEED,
        "normalization": ["Unicode NFKC", "统一换行", "题面和选项首尾空白清理"],
        "excluded_fields": ["cot_content"], "task_count": len(tasks),
        "selected_upstream_ids": [item["upstream_id"] for item in tasks],
    }
    METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return tasks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet", type=Path)
    args = parser.parse_args()
    tasks = build(args.parquet)
    print(json.dumps({"task_count": len(tasks), "output": str(OUTPUT_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

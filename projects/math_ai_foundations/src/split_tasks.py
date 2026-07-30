"""生成确定且能感知模板家族的训练、验证、测试划分。

同一个模板家族的变体会留在同一集合。这比逐条随机划分更严格，
可以避免用训练阶段已经见过的近似表述进行测试。
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from data_io import ALLOWED_TOPICS, DEFAULT_DATA_PATH, load_and_validate_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "derived" / "topic_classification_splits.jsonl"
DEFAULT_SEED = 20260727
SPLIT_FAMILY_COUNTS = {"train": 3, "validation": 1, "test": 1}


def create_split(records: list[dict[str, Any]], seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    """把每主题五个四题家族划为固定的 12/4/4 条训练、验证和测试记录。"""
    by_topic: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        by_topic[record["topic"]][record["template_family"]].append(record)

    # 使用独立随机数生成器而不是全局随机状态；在另一台机器上复用该种子也应得到同一划分。
    rng = random.Random(seed)
    assigned: list[dict[str, Any]] = []
    for topic in sorted(ALLOWED_TOPICS):
        families = list(by_topic[topic].items())
        if len(families) != 5 or any(len(items) != 4 for _, items in families):
            raise ValueError(f"{topic} must contain five families of four tasks for the Stage 1 split.")
        # 打乱的是“家族”而不是单条记录；否则训练过某个表述变体后，测试集中
        # 还可能出现几乎相同的变体，导致评估分数虚高。
        rng.shuffle(families)
        cursor = 0
        for split_name, family_count in SPLIT_FAMILY_COUNTS.items():
            for family, items in families[cursor: cursor + family_count]:
                for item in items:
                    assigned.append({**item, "split": split_name, "split_seed": seed})
            cursor += family_count

    return sorted(assigned, key=lambda record: record["id"])


def write_split(records: list[dict[str, Any]], destination: Path) -> None:
    """把带划分标签的记录写为 UTF-8 JSONL。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    """校验源数据，生成 family-aware 划分并写入派生数据文件。"""
    parser = argparse.ArgumentParser(description="Build the family-aware Stage 1 topic-classification split.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    validation = load_and_validate_jsonl(args.data)
    if validation.errors:
        print(*validation.errors, sep="\n")
        return 1
    split_records = create_split(validation.records, args.seed)
    write_split(split_records, args.output)
    print(f"Wrote {len(split_records)} split records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

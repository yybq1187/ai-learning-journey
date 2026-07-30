"""为阶段一学习数据提供小型、透明的答案检查。

精确匹配的能力边界是有意收窄的；关键词规则只报告指定概念是否出现，
不会判断一段证明在数学上是否成立。
"""

from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path
from typing import Any

from data_io import DEFAULT_DATA_PATH, load_and_validate_jsonl


def normalize_answer(text: str) -> str:
    """只统一无关紧要的呈现差异，不尝试进行符号代数等价判断。"""
    # NFKC 能统一全角标点和视觉相同的 Unicode 写法；它不会尝试改写代数式，
    # 因为代数等价判断需要更专门的符号工具。
    normalized = unicodedata.normalize("NFKC", text).lower()
    return "".join(normalized.split()).replace("＝", "=").replace("，", ",")


def verify_answer(record: dict[str, Any], candidate: str) -> dict[str, Any]:
    """返回可以检查的匹配证据，而不只给出通过或失败。"""
    if not candidate.strip():
        return {"task_id": record["id"], "passed": False, "reason": "candidate answer is blank"}
    if record["answer_kind"] == "exact":
        expected = normalize_answer(record["reference_answer"])
        actual = normalize_answer(candidate)
        return {"task_id": record["id"], "passed": actual == expected, "kind": "exact",
                "normalized_expected": expected, "normalized_candidate": actual}

    # 关键词匹配是一种最小且可检查的 rubric，不等于审查论证是否数学上有效。
    normalized_candidate = normalize_answer(candidate)
    matched = [keyword for keyword in record["required_keywords"] if normalize_answer(keyword) in normalized_candidate]
    missing = [keyword for keyword in record["required_keywords"] if keyword not in matched]
    return {"task_id": record["id"], "passed": not missing, "kind": "keyword_rubric",
            "matched_keywords": matched, "missing_keywords": missing}


def main() -> int:
    """从命令行读取任务 ID 和候选答案，并打印检查结果。"""
    parser = argparse.ArgumentParser(description="Verify one candidate answer against a Stage 1 task.")
    parser.add_argument("task_id", help="Task ID, for example math-001")
    parser.add_argument("candidate", help="Candidate answer to check")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    args = parser.parse_args()
    result = load_and_validate_jsonl(args.data)
    if result.errors:
        print(*result.errors, sep="\n")
        return 1
    record = next((item for item in result.records if item["id"] == args.task_id), None)
    if record is None:
        print(f"Unknown task id: {args.task_id}")
        return 1
    print(verify_answer(record, args.candidate))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

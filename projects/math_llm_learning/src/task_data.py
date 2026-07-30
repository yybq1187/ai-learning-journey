"""读取阶段二任务数据，并维护模型输入与评测答案之间的边界。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "tasks" / "math_llm_tasks.jsonl"
ALLOWED_TOPICS = {"algebra", "calculus", "linear_algebra", "probability", "statistics"}
ALLOWED_DIFFICULTIES = {"easy", "medium", "hard"}
ALLOWED_ANSWER_KINDS = {"exact", "keyword_rubric"}
INPUT_STRING_FIELDS = ("id", "source_task_id", "topic", "difficulty", "question", "source_note")


@dataclass(frozen=True)
class ValidationResult:
    """保存通过校验的任务，以及带行号的全部错误信息。"""

    records: list[dict[str, Any]]
    errors: list[str]


def _validate_record(raw_record: Any, line_number: int) -> list[str]:
    """校验一条任务的数据类型、取值范围和答案规则。"""
    prefix = f"第 {line_number} 行："
    if not isinstance(raw_record, dict):
        return [prefix + "记录必须是 JSON 对象。"]

    errors: list[str] = []
    required_fields = INPUT_STRING_FIELDS + ("evaluation",)
    missing = [field for field in required_fields if field not in raw_record]
    if missing:
        return [prefix + f"缺少字段：{', '.join(missing)}。"]

    invalid_strings = [
        field for field in INPUT_STRING_FIELDS
        if not isinstance(raw_record[field], str) or not raw_record[field].strip()
    ]
    if invalid_strings:
        errors.append(prefix + f"字段必须是非空字符串：{', '.join(invalid_strings)}。")
    if isinstance(raw_record["topic"], str) and raw_record["topic"] not in ALLOWED_TOPICS:
        errors.append(prefix + "topic 不在允许的五个主题中。")
    if isinstance(raw_record["difficulty"], str) and raw_record["difficulty"] not in ALLOWED_DIFFICULTIES:
        errors.append(prefix + "difficulty 必须是 easy、medium 或 hard。")

    evaluation = raw_record["evaluation"]
    if not isinstance(evaluation, dict):
        errors.append(prefix + "evaluation 必须是 JSON 对象。")
        return errors
    evaluation_fields = ("reference_answer", "answer_kind", "required_keywords")
    evaluation_missing = [field for field in evaluation_fields if field not in evaluation]
    if evaluation_missing:
        errors.append(prefix + f"evaluation 缺少字段：{', '.join(evaluation_missing)}。")
        return errors
    if not isinstance(evaluation["reference_answer"], str) or not evaluation["reference_answer"].strip():
        errors.append(prefix + "reference_answer 必须是非空字符串。")
    answer_kind = evaluation["answer_kind"]
    if answer_kind not in ALLOWED_ANSWER_KINDS:
        errors.append(prefix + "answer_kind 必须是 exact 或 keyword_rubric。")
    keywords = evaluation["required_keywords"]
    if not isinstance(keywords, list) or any(not isinstance(item, str) or not item.strip() for item in keywords):
        errors.append(prefix + "required_keywords 必须是非空字符串组成的列表。")
    elif answer_kind == "exact" and keywords:
        errors.append(prefix + "exact 任务的 required_keywords 必须为空。")
    elif answer_kind == "keyword_rubric" and not keywords:
        errors.append(prefix + "keyword_rubric 任务至少需要一个关键词。")
    return errors


def load_and_validate_tasks(path: Path = DEFAULT_DATA_PATH) -> ValidationResult:
    """读取 UTF-8 JSONL，并同时检查重复 ID、源 ID 和题目文本。"""
    if not path.is_file():
        return ValidationResult([], [f"数据文件不存在：{path}"])

    records: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_source_ids: set[str] = set()
    seen_questions: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw_record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"第 {line_number} 行：JSON 无效（{exc.msg}）。")
            continue
        record_errors = _validate_record(raw_record, line_number)
        if isinstance(raw_record, dict):
            duplicate_checks = (
                ("id", seen_ids, "重复任务 ID"),
                ("source_task_id", seen_source_ids, "重复阶段一源 ID"),
                ("question", seen_questions, "重复题目文本"),
            )
            for field, seen_values, message in duplicate_checks:
                value = raw_record.get(field)
                if isinstance(value, str) and value in seen_values:
                    record_errors.append(f"第 {line_number} 行：{message}：{value}")
        errors.extend(record_errors)
        if record_errors:
            continue
        records.append(raw_record)
        seen_ids.add(raw_record["id"])
        seen_source_ids.add(raw_record["source_task_id"])
        seen_questions.add(raw_record["question"])
    return ValidationResult(records, errors)


def build_prompt_input(record: dict[str, Any]) -> dict[str, str]:
    """只返回允许进入提示词的字段，主动排除 reference_answer 等评测信息。"""
    return {
        "task_id": record["id"],
        "topic": record["topic"],
        "difficulty": record["difficulty"],
        "question": record["question"],
    }


def summarize_tasks(records: list[dict[str, Any]]) -> dict[str, Any]:
    """生成便于终端和测试复用的稳定计数。"""
    return {
        "task_count": len(records),
        "topic_counts": dict(sorted(Counter(record["topic"] for record in records).items())),
        "answer_kind_counts": dict(sorted(Counter(record["evaluation"]["answer_kind"] for record in records).items())),
    }


def main() -> int:
    """校验默认或指定数据文件，并打印 JSON 汇总。"""
    parser = argparse.ArgumentParser(description="校验阶段二数学任务数据。")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    args = parser.parse_args()
    result = load_and_validate_tasks(args.data)
    if result.errors:
        print("数据校验失败：")
        print(*[f"  - {error}" for error in result.errors], sep="\n")
        return 1
    print(json.dumps(summarize_tasks(result.records), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


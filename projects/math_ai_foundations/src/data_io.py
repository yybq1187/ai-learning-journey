"""读取并校验阶段一中文数学学习数据。

校验器会在一次运行中收集所有能够发现的行级问题。相较于遇到第一个错误就停止，
这种方式更适合逐项修复小型数据集。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sample" / "math_tasks_sample.jsonl"

STRING_FIELDS = (
    "id", "topic", "subtopic", "template_family", "difficulty", "question_type",
    "question", "answer_format", "verifier_type", "source_note", "reference_answer", "answer_kind",
)
REQUIRED_FIELDS = STRING_FIELDS + ("required_keywords",)
ALLOWED_TOPICS = {"algebra", "calculus", "linear_algebra", "probability", "statistics"}
ALLOWED_DIFFICULTIES = {"easy", "medium", "hard"}
ALLOWED_ANSWER_KINDS = {"exact", "keyword_rubric"}


@dataclass(frozen=True)
class ValidationResult:
    """同时保存有效记录和累计得到的全部数据质量错误。"""

    records: list[dict[str, Any]]
    errors: list[str]


def _validate_record(raw_record: Any, line_number: int, seen_ids: set[str]) -> tuple[dict[str, Any] | None, list[str]]:
    """校验单条对象但不抛异常，以便继续报告后续行的问题。"""
    prefix = f"Line {line_number}:"
    if not isinstance(raw_record, dict):
        return None, [f"{prefix} a record must be a JSON object."]

    # 先检查字段是否齐全，再检查取值含义；这样后面的错误信息才能安全读取字段。
    missing = [field for field in REQUIRED_FIELDS if field not in raw_record]
    if missing:
        return None, [f"{prefix} missing required field(s): {', '.join(missing)}."]

    errors: list[str] = []
    non_strings = [field for field in STRING_FIELDS if not isinstance(raw_record[field], str)]
    if non_strings:
        errors.append(f"{prefix} field(s) must be strings: {', '.join(non_strings)}.")
    blank = [field for field in STRING_FIELDS if isinstance(raw_record[field], str) and not raw_record[field].strip()]
    if blank:
        errors.append(f"{prefix} field(s) cannot be blank: {', '.join(blank)}.")

    keywords = raw_record["required_keywords"]
    if not isinstance(keywords, list) or any(not isinstance(item, str) or not item.strip() for item in keywords):
        errors.append(f"{prefix} required_keywords must be a list of non-empty strings.")

    if isinstance(raw_record["topic"], str) and raw_record["topic"] not in ALLOWED_TOPICS:
        errors.append(f"{prefix} topic must be one of {', '.join(sorted(ALLOWED_TOPICS))}.")
    if isinstance(raw_record["difficulty"], str) and raw_record["difficulty"] not in ALLOWED_DIFFICULTIES:
        errors.append(f"{prefix} difficulty must be one of {', '.join(sorted(ALLOWED_DIFFICULTIES))}.")
    if isinstance(raw_record["answer_kind"], str) and raw_record["answer_kind"] not in ALLOWED_ANSWER_KINDS:
        errors.append(f"{prefix} answer_kind must be one of {', '.join(sorted(ALLOWED_ANSWER_KINDS))}.")
    # 答案类型决定关键词列表是否有意义，避免验证器悄悄采用错误的评测规则。
    if raw_record.get("answer_kind") == "exact" and keywords:
        errors.append(f"{prefix} exact answers must use an empty required_keywords list.")
    if raw_record.get("answer_kind") == "keyword_rubric" and not keywords:
        errors.append(f"{prefix} keyword_rubric answers require at least one keyword.")

    task_id = raw_record["id"]
    if isinstance(task_id, str) and task_id in seen_ids:
        errors.append(f"{prefix} duplicate id '{task_id}'.")
    if errors:
        return None, errors

    # 只有通过校验的记录才占用 ID，坏行不能掩盖后面恰好复用该 ID 的有效记录。
    seen_ids.add(task_id)
    return {field: raw_record[field] for field in REQUIRED_FIELDS}, []


def load_and_validate_jsonl(path: Path) -> ValidationResult:
    """读取 UTF-8 JSONL 数据，并一次性收集所有模式错误。"""
    if not path.is_file():
        return ValidationResult([], [f"Data file does not exist: {path}"])

    records: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            raw_record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_number}: invalid JSON ({exc.msg}).")
            continue
        record, record_errors = _validate_record(raw_record, line_number, seen_ids)
        errors.extend(record_errors)
        if record is not None:
            records.append(record)
    return ValidationResult(records, errors)


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """返回稳定且可序列化的计数，供报告和回归测试共同使用。"""
    def counts(field: str) -> dict[str, int]:
        """统计一个字段并按标签排序，保证多次报告的输出顺序稳定。"""
        return dict(sorted(Counter(str(record[field]) for record in records).items()))

    return {
        "task_count": len(records),
        "topic_counts": counts("topic"),
        "difficulty_counts": counts("difficulty"),
        "question_type_counts": counts("question_type"),
        "verifier_type_counts": counts("verifier_type"),
        "answer_kind_counts": counts("answer_kind"),
    }


def format_text_summary(summary: dict[str, Any]) -> str:
    """把结构化汇总转换为适合终端阅读的多行文本。"""
    lines = [f"Validated task count: {summary['task_count']}"]
    for section in ("topic_counts", "difficulty_counts", "question_type_counts", "verifier_type_counts", "answer_kind_counts"):
        lines.extend(("", section.replace("_", " ").title() + ":"))
        lines.extend(f"  - {label}: {count}" for label, count in summary[section].items())
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """定义数据路径和输出格式两个命令行参数。"""
    parser = argparse.ArgumentParser(description="Validate and summarize the Stage 1 math-task learning dataset.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to a UTF-8 JSONL data file.")
    parser.add_argument("--format", choices=("text", "json"), default="text", help="Summary output format.")
    return parser


def main() -> int:
    """运行数据校验，并按选择的格式打印汇总。"""
    args = build_parser().parse_args()
    result = load_and_validate_jsonl(args.data)
    if result.errors:
        print("Validation failed:")
        print(*[f"  - {error}" for error in result.errors], sep="\n")
        return 1
    summary = summarize_records(result.records)
    print(json.dumps(summary, ensure_ascii=False, indent=2) if args.format == "json" else format_text_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

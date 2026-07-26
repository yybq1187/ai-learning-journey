"""Read, validate, and summarize the first-week math-task JSONL sample."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sample" / "math_tasks_sample.jsonl"

REQUIRED_FIELDS = (
    "id",
    "topic",
    "subtopic",
    "difficulty",
    "question_type",
    "question",
    "answer_format",
    "verifier_type",
    "source_note",
)
ALLOWED_DIFFICULTIES = {"easy", "medium", "hard"}


@dataclass(frozen=True)
class ValidationResult:
    """The records that passed validation and the errors that need attention."""

    records: list[dict[str, str]]
    errors: list[str]


def load_and_validate_jsonl(path: Path) -> ValidationResult:
    """Load a UTF-8 JSONL file and collect all data-quality errors at once."""
    records: list[dict[str, str]] = []
    errors: list[str] = []
    seen_ids: set[str] = set()

    if not path.is_file():
        return ValidationResult([], [f"Data file does not exist: {path}"])

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue

        try:
            raw_record: Any = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_number}: invalid JSON ({exc.msg}).")
            continue

        if not isinstance(raw_record, dict):
            errors.append(f"Line {line_number}: a record must be a JSON object.")
            continue

        missing = [field for field in REQUIRED_FIELDS if field not in raw_record]
        if missing:
            errors.append(f"Line {line_number}: missing required field(s): {', '.join(missing)}.")
            continue

        non_string_fields = [field for field in REQUIRED_FIELDS if not isinstance(raw_record[field], str)]
        if non_string_fields:
            errors.append(f"Line {line_number}: field(s) must be strings: {', '.join(non_string_fields)}.")
            continue

        blank_fields = [field for field in REQUIRED_FIELDS if not raw_record[field].strip()]
        if blank_fields:
            errors.append(f"Line {line_number}: field(s) cannot be blank: {', '.join(blank_fields)}.")
            continue

        task_id = raw_record["id"]
        if task_id in seen_ids:
            errors.append(f"Line {line_number}: duplicate id '{task_id}'.")
            continue

        if raw_record["difficulty"] not in ALLOWED_DIFFICULTIES:
            allowed = ", ".join(sorted(ALLOWED_DIFFICULTIES))
            errors.append(f"Line {line_number}: difficulty must be one of {allowed}.")
            continue

        seen_ids.add(task_id)
        records.append({field: raw_record[field] for field in REQUIRED_FIELDS})

    return ValidationResult(records, errors)


def summarize_records(records: list[dict[str, str]]) -> dict[str, Any]:
    """Return a stable, JSON-serializable summary for the validated records."""
    return {
        "task_count": len(records),
        "topic_counts": dict(sorted(Counter(record["topic"] for record in records).items())),
        "difficulty_counts": dict(sorted(Counter(record["difficulty"] for record in records).items())),
        "question_type_counts": dict(sorted(Counter(record["question_type"] for record in records).items())),
        "verifier_type_counts": dict(sorted(Counter(record["verifier_type"] for record in records).items())),
    }


def format_text_summary(summary: dict[str, Any]) -> str:
    """Format the summary so that it is easy to read in a first terminal run."""
    lines = [f"Validated task count: {summary['task_count']}"]
    for section in ("topic_counts", "difficulty_counts", "question_type_counts", "verifier_type_counts"):
        lines.append("")
        lines.append(section.replace("_", " ").title() + ":")
        for label, count in summary[section].items():
            lines.append(f"  - {label}: {count}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and summarize the first-week math-task sample.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to a UTF-8 JSONL data file.")
    parser.add_argument("--format", choices=("text", "json"), default="text", help="Summary output format.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = load_and_validate_jsonl(args.data)
    if result.errors:
        print("Validation failed:")
        for error in result.errors:
            print(f"  - {error}")
        return 1

    summary = summarize_records(result.records)
    if args.format == "json":
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_text_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

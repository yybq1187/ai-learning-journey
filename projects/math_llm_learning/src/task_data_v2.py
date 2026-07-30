"""校验阶段三 60 条数学任务、评分契约与家族隔离划分。"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "math_tasks_v2.jsonl"
DEFAULT_SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
ALLOWED_TOPICS = {"algebra", "calculus", "linear_algebra", "probability", "statistics"}
ALLOWED_DIFFICULTIES = {"basic", "advanced", "confusable"}
ALLOWED_TASK_TYPES = {"deterministic", "concept", "explanation"}
ALLOWED_SPLITS = {"development", "calibration", "holdout"}
ALLOWED_METHODS = {"exact", "numeric", "symbolic", "concept", "review"}
EXPECTED_TOPIC_COUNTS = {topic: 12 for topic in ALLOWED_TOPICS}
EXPECTED_SPLIT_COUNTS = {"development": 30, "calibration": 15, "holdout": 15}
EXPECTED_TYPE_COUNTS = {"deterministic": 30, "concept": 15, "explanation": 15}


@dataclass(frozen=True)
class ValidationResult:
    """保存有效记录和全部带行号的错误。"""

    records: list[dict[str, Any]]
    errors: list[str]


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_concept_groups(groups: Any, prefix: str) -> list[str]:
    """检查概念组 ID 唯一，且每组至少包含一个明确表达。"""
    if not isinstance(groups, list) or not groups:
        return [prefix + "concept/review 方法至少需要一个 concept_group。"]
    errors: list[str] = []
    group_ids: set[str] = set()
    for index, group in enumerate(groups, start=1):
        label = f"{prefix}concept_groups 第 {index} 组："
        if not isinstance(group, dict):
            errors.append(label + "必须是 JSON 对象。")
            continue
        group_id = group.get("group_id")
        alternatives = group.get("alternatives")
        if not _nonempty_string(group_id):
            errors.append(label + "group_id 必须是非空字符串。")
        elif group_id in group_ids:
            errors.append(label + f"group_id 重复：{group_id}。")
        else:
            group_ids.add(group_id)
        if not isinstance(alternatives, list) or not alternatives or any(
            not _nonempty_string(item) for item in alternatives
        ):
            errors.append(label + "alternatives 必须是非空字符串列表。")
    return errors


def _validate_record(record: Any, line_number: int) -> list[str]:
    prefix = f"第 {line_number} 行："
    if not isinstance(record, dict):
        return [prefix + "记录必须是 JSON 对象。"]
    required_strings = (
        "id", "family_id", "topic", "difficulty", "task_type", "split", "question",
        "ambiguity_note", "source_note", "source_license",
    )
    required = (*required_strings, "expected_source_ids", "verification")
    missing = [field for field in required if field not in record]
    if missing:
        return [prefix + "缺少字段：" + "、".join(missing) + "。"]
    errors = [prefix + f"{field} 必须是非空字符串。" for field in required_strings if not _nonempty_string(record[field])]
    for field, allowed in (
        ("topic", ALLOWED_TOPICS),
        ("difficulty", ALLOWED_DIFFICULTIES),
        ("task_type", ALLOWED_TASK_TYPES),
        ("split", ALLOWED_SPLITS),
    ):
        if isinstance(record[field], str) and record[field] not in allowed:
            errors.append(prefix + f"{field} 取值不受支持：{record[field]}。")
    source_ids = record["expected_source_ids"]
    if not isinstance(source_ids, list) or any(not _nonempty_string(item) for item in source_ids):
        errors.append(prefix + "expected_source_ids 必须是字符串列表，可以为空。")

    verification = record["verification"]
    if not isinstance(verification, dict):
        errors.append(prefix + "verification 必须是 JSON 对象。")
        return errors
    if not _nonempty_string(verification.get("method")) or verification.get("method") not in ALLOWED_METHODS:
        errors.append(prefix + "verification.method 取值不受支持。")
        return errors
    if not _nonempty_string(verification.get("reference_answer")):
        errors.append(prefix + "verification.reference_answer 必须是非空字符串。")
    forms = verification.get("allowed_equivalent_forms")
    if not isinstance(forms, list) or any(not _nonempty_string(item) for item in forms):
        errors.append(prefix + "allowed_equivalent_forms 必须是字符串列表。")
    method = verification["method"]
    groups = verification.get("concept_groups")
    if method in {"concept", "review"}:
        errors.extend(_validate_concept_groups(groups, prefix))
    elif groups != []:
        errors.append(prefix + f"{method} 方法的 concept_groups 必须为空列表。")
    symbols = verification.get("allowed_symbols")
    if method == "symbolic":
        if not isinstance(symbols, list) or not symbols or any(not _nonempty_string(item) for item in symbols):
            errors.append(prefix + "symbolic 方法至少需要一个 allowed_symbol。")
    elif symbols != []:
        errors.append(prefix + f"{method} 方法的 allowed_symbols 必须为空列表。")
    tolerance = verification.get("tolerance")
    if method == "numeric" and not _nonempty_string(tolerance):
        errors.append(prefix + "numeric 方法需要字符串形式的 tolerance。")
    elif method != "numeric" and tolerance != "0":
        errors.append(prefix + f"{method} 方法的 tolerance 应固定为字符串 0。")
    expected_type = "deterministic" if method in {"exact", "numeric", "symbolic"} else "concept" if method == "concept" else "explanation"
    if record.get("task_type") != expected_type:
        errors.append(prefix + f"task_type 与 verification.method 不一致，预期 {expected_type}。")
    return errors


def load_and_validate_tasks(path: Path = DEFAULT_DATA_PATH, *, enforce_dataset_contract: bool = True) -> ValidationResult:
    """读取 JSONL，并检查唯一性、规模、平衡与 family 泄漏。"""
    if not path.is_file():
        return ValidationResult([], [f"数据文件不存在：{path}"])
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    family_splits: dict[str, set[str]] = defaultdict(set)
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"第 {line_number} 行：JSON 无效（{exc.msg}）。")
            continue
        record_errors = _validate_record(record, line_number)
        if isinstance(record, dict):
            task_id = record.get("id")
            question = record.get("question")
            if isinstance(task_id, str) and task_id in seen_ids:
                record_errors.append(f"第 {line_number} 行：重复任务 ID：{task_id}。")
            if isinstance(question, str) and question in seen_questions:
                record_errors.append(f"第 {line_number} 行：重复题目文本：{question}。")
        errors.extend(record_errors)
        if record_errors:
            continue
        records.append(record)
        seen_ids.add(record["id"])
        seen_questions.add(record["question"])
        family_splits[record["family_id"]].add(record["split"])

    leaking = {family: sorted(splits) for family, splits in family_splits.items() if len(splits) > 1}
    if leaking:
        errors.append("题目家族跨越数据划分：" + json.dumps(leaking, ensure_ascii=False, sort_keys=True))
    if enforce_dataset_contract and not errors:
        topic_counts = Counter(record["topic"] for record in records)
        split_counts = Counter(record["split"] for record in records)
        type_counts = Counter(record["task_type"] for record in records)
        if len(records) != 60:
            errors.append(f"任务总数应为 60，实际为 {len(records)}。")
        if dict(topic_counts) != EXPECTED_TOPIC_COUNTS:
            errors.append(f"主题分布应为每类 12 条，实际为 {dict(sorted(topic_counts.items()))}。")
        if dict(split_counts) != EXPECTED_SPLIT_COUNTS:
            errors.append(f"划分应为 30/15/15，实际为 {dict(sorted(split_counts.items()))}。")
        if dict(type_counts) != EXPECTED_TYPE_COUNTS:
            errors.append(f"题型应约定为 30/15/15，实际为 {dict(sorted(type_counts.items()))}。")
        for topic in ALLOWED_TOPICS:
            per_topic_splits = Counter(record["split"] for record in records if record["topic"] == topic)
            if per_topic_splits != Counter({"development": 6, "calibration": 3, "holdout": 3}):
                errors.append(f"{topic} 的划分不是 6/3/3：{dict(per_topic_splits)}。")
    return ValidationResult(records, errors)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """生成稳定的公开数据质量摘要。"""
    family_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        family_splits[record["family_id"]].add(record["split"])
    return {
        "task_count": len(records),
        "unique_id_count": len({record["id"] for record in records}),
        "unique_question_count": len({record["question"] for record in records}),
        "family_count": len(family_splits),
        "family_leakage_count": sum(len(splits) > 1 for splits in family_splits.values()),
        "topic_counts": dict(sorted(Counter(record["topic"] for record in records).items())),
        "split_counts": dict(sorted(Counter(record["split"] for record in records).items())),
        "task_type_counts": dict(sorted(Counter(record["task_type"] for record in records).items())),
        "verification_method_counts": dict(sorted(Counter(record["verification"]["method"] for record in records).items())),
        "source_boundary": "60 条题面均为自编学习任务；教材 source_id 只用于后续检索，不是题面来源。",
    }


def write_split_files(records: list[dict[str, Any]], directory: Path = DEFAULT_SPLIT_DIR) -> list[Path]:
    """按已写入记录的固定 split 字段生成三个可复查文件。"""
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for split in ("development", "calibration", "holdout"):
        path = directory / f"math_tasks_v2_{split}.jsonl"
        selected = [record for record in records if record["split"] == split]
        path.write_text(
            "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in selected),
            encoding="utf-8",
            newline="\n",
        )
        paths.append(path)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="校验阶段三数学任务集 v2。")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--write-splits", action="store_true")
    args = parser.parse_args()
    result = load_and_validate_tasks(args.data)
    if result.errors:
        print(*[f"- {error}" for error in result.errors], sep="\n")
        return 1
    if args.write_splits:
        write_split_files(result.records)
    print(json.dumps(summarize(result.records), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

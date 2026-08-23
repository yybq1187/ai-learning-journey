"""阶段七任务读取、校验和模型可见投影。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK_PATH = PROJECT_ROOT / "data" / "math_tasks_v5.jsonl"
MODEL_FIELDS = ("task_id", "topic", "task_type", "question", "answer_type", "options")
PRIVATE_FIELDS = {"correct_option", "upstream_id", "upstream_source", "source_revision"}


def load_tasks_v5(path: Path = TASK_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_tasks_v5(tasks: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    required = set(MODEL_FIELDS) | PRIVATE_FIELDS | {"split", "source_dataset", "license"}
    ids: list[str] = []
    upstream: list[str] = []
    for index, task in enumerate(tasks, start=1):
        missing = sorted(required - set(task))
        if missing:
            errors.append(f"第 {index} 条缺少字段：{', '.join(missing)}")
            continue
        ids.append(task["task_id"]); upstream.append(task["upstream_id"])
        options = task["options"]
        if not isinstance(options, list) or not 4 <= len(options) <= 10 or len(set(options)) != len(options):
            errors.append(f"{task['task_id']} 选项无效。")
        valid = {chr(65 + i) for i in range(len(options))}
        if task["correct_option"] not in valid:
            errors.append(f"{task['task_id']} 正确选项不在候选范围。")
    if len(tasks) != 60: errors.append("任务总数不是 60。")
    if len(set(ids)) != len(ids): errors.append("任务 ID 不唯一。")
    if len(set(upstream)) != len(upstream): errors.append("上游 ID 不唯一。")
    if Counter(task.get("split") for task in tasks) != Counter({"development": 20, "calibration": 20, "evaluation": 20}):
        errors.append("集合分布不是 20/20/20。")
    return errors


def model_projection_v5(task: dict[str, Any]) -> dict[str, Any]:
    """构造唯一允许进入 Prompt 的任务投影。"""
    return {field: task[field] for field in MODEL_FIELDS}


def evaluation_tasks_v5() -> list[dict[str, Any]]:
    tasks = load_tasks_v5()
    errors = validate_tasks_v5(tasks)
    if errors:
        raise ValueError("；".join(errors))
    return [task for task in tasks if task["split"] == "evaluation"]

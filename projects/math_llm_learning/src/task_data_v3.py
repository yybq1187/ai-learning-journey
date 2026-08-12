"""阶段五协议封存任务的数据契约与泄漏边界。

阶段五把模型可见字段与本地评测字段放在同一条 JSONL 记录中，便于离线复现；
真正构造提示词时只能调用 :func:`to_model_input`。这样既能保留完整审计信息，也能
通过自动化测试证明参考值、概念组、工具参数和预期来源不会进入模型输入。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "math_tasks_v3.jsonl"
SPLITS = ("development", "calibration", "protocol_sealed_evaluation")
TOPICS = ("algebra", "calculus", "linear_algebra", "probability", "statistics")
TASK_TYPES = ("deterministic", "concept", "explanation")
ANSWER_TYPES = (
    "rational", "decimal", "equation_solution", "symbolic_expression", "boolean", "concept"
)
PUBLIC_FIELDS = (
    "task_id", "topic", "task_type", "question", "answer_type", "allowed_variables"
)
REQUIRED_FIELDS = {
    *PUBLIC_FIELDS,
    "split", "task_family", "source_note", "reference_value", "evaluation_method",
    "absolute_tolerance", "concept_groups", "accepted_surface_forms",
    "expected_source_ids", "expected_evidence_unit_ids", "tool_contract",
    "robustness_pair_id", "pair_role",
}
EXPECTED_TOOL_BY_TOPIC = {
    "algebra": "solve_linear_equation",
    "calculus": "differentiate_expression",
    "linear_algebra": "dot_product",
    "probability": "finite_uniform_probability",
    "statistics": "weighted_mean",
}


@dataclass(frozen=True)
class TaskValidation:
    records: list[dict[str, Any]]
    errors: list[str]

    @property
    def passed(self) -> bool:
        return not self.errors


def _nonempty_strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) and item.strip() for item in value)


def _validate_concept_groups(value: Any, task_id: str) -> list[str]:
    if not isinstance(value, list):
        return [f"{task_id}: concept_groups 必须是列表。"]
    errors: list[str] = []
    group_ids: set[str] = set()
    for index, group in enumerate(value, start=1):
        if not isinstance(group, dict) or set(group) != {"group_id", "accepted_forms"}:
            errors.append(f"{task_id}: 第 {index} 个概念组字段不完整或含未知字段。")
            continue
        group_id = group["group_id"]
        forms = group["accepted_forms"]
        if not isinstance(group_id, str) or not group_id.strip() or group_id in group_ids:
            errors.append(f"{task_id}: 概念组 ID 为空或重复。")
        else:
            group_ids.add(group_id)
        if not _nonempty_strings(forms) or len(forms) != len(set(forms)):
            errors.append(f"{task_id}: accepted_forms 必须是无重复的非空字符串列表。")
    return errors


def _validate_tool_contract(task: dict[str, Any]) -> list[str]:
    task_id = str(task.get("task_id", "<unknown>"))
    contract = task.get("tool_contract")
    if task.get("task_type") != "deterministic":
        return [] if contract is None else [f"{task_id}: 非确定性题不能携带工具契约。"]
    required = {
        "task_id", "tool_applicable", "tool_name", "tool_args",
        "expected_evidence_kind", "design_note",
    }
    if not isinstance(contract, dict) or set(contract) != required:
        return [f"{task_id}: 确定性题必须包含字段完整的工具契约。"]
    errors: list[str] = []
    if contract["task_id"] != task_id:
        errors.append(f"{task_id}: 工具契约 task_id 不一致。")
    if contract["tool_applicable"] is not True:
        errors.append(f"{task_id}: 阶段五确定性题必须明确允许一个工具。")
    if contract["tool_name"] != EXPECTED_TOOL_BY_TOPIC.get(task.get("topic")):
        errors.append(f"{task_id}: 工具名称与主题的冻结路由不一致。")
    if not isinstance(contract["tool_args"], dict) or not contract["tool_args"]:
        errors.append(f"{task_id}: tool_args 必须是非空对象。")
    if contract["expected_evidence_kind"] not in {"symbolic_exact", "numeric_exact"}:
        errors.append(f"{task_id}: expected_evidence_kind 无效。")
    if not isinstance(contract["design_note"], str) or not contract["design_note"].strip():
        errors.append(f"{task_id}: design_note 不能为空。")
    return errors


def validate_task(task: Any, line_number: int) -> list[str]:
    """校验单条任务，错误中保留 JSONL 行号，便于直接定位数据。"""
    if not isinstance(task, dict):
        return [f"第 {line_number} 行：顶层必须是 JSON 对象。"]
    task_id = task.get("task_id") if isinstance(task.get("task_id"), str) else f"第 {line_number} 行"
    errors: list[str] = []
    missing = sorted(REQUIRED_FIELDS - set(task))
    extra = sorted(set(task) - REQUIRED_FIELDS)
    if missing:
        errors.append(f"{task_id}: 缺少字段：{', '.join(missing)}。")
    if extra:
        errors.append(f"{task_id}: 出现未知字段：{', '.join(extra)}。")
    if missing:
        return errors

    if not task["task_id"].strip():
        errors.append(f"第 {line_number} 行：task_id 不能为空。")
    if task["split"] not in SPLITS:
        errors.append(f"{task_id}: split 无效。")
    if task["topic"] not in TOPICS:
        errors.append(f"{task_id}: topic 无效。")
    if task["task_type"] not in TASK_TYPES:
        errors.append(f"{task_id}: task_type 无效。")
    if task["answer_type"] not in ANSWER_TYPES:
        errors.append(f"{task_id}: answer_type 无效。")
    for field in ("question", "task_family", "source_note", "reference_value", "evaluation_method"):
        if not isinstance(task[field], str) or not task[field].strip():
            errors.append(f"{task_id}: {field} 必须是非空字符串。")
    if not _nonempty_strings(task["allowed_variables"]):
        if task["allowed_variables"] != []:
            errors.append(f"{task_id}: allowed_variables 必须是字符串列表。")
    elif len(task["allowed_variables"]) != len(set(task["allowed_variables"])):
        errors.append(f"{task_id}: allowed_variables 不能重复。")
    if not _nonempty_strings(task["accepted_surface_forms"]):
        errors.append(f"{task_id}: accepted_surface_forms 不能为空。")
    for field in ("expected_source_ids", "expected_evidence_unit_ids"):
        if not _nonempty_strings(task[field]) or len(task[field]) != len(set(task[field])):
            errors.append(f"{task_id}: {field} 必须是无重复的非空字符串列表。")
    if not isinstance(task["absolute_tolerance"], str):
        errors.append(f"{task_id}: absolute_tolerance 必须是字符串。")
    else:
        try:
            tolerance = Decimal(task["absolute_tolerance"])
            if not tolerance.is_finite() or tolerance < 0:
                raise InvalidOperation
        except (InvalidOperation, ValueError):
            errors.append(f"{task_id}: absolute_tolerance 必须是有限非负十进制数。")

    if task["task_type"] == "deterministic":
        if task["answer_type"] == "concept" or task["concept_groups"]:
            errors.append(f"{task_id}: 确定性题不能使用 concept 答案或概念组。")
        if not isinstance(task["robustness_pair_id"], str) or not task["robustness_pair_id"].strip():
            errors.append(f"{task_id}: 确定性题必须属于稳健性配对。")
        if task["pair_role"] not in {"original", "variant"}:
            errors.append(f"{task_id}: 确定性题 pair_role 必须是 original 或 variant。")
    else:
        if task["answer_type"] != "concept":
            errors.append(f"{task_id}: 概念题和解释题必须使用 concept 评测层。")
        errors.extend(_validate_concept_groups(task["concept_groups"], task_id))
        if not task["concept_groups"]:
            errors.append(f"{task_id}: 概念题和解释题至少需要一个概念组。")
        if task["robustness_pair_id"] is not None or task["pair_role"] != "not_applicable":
            errors.append(f"{task_id}: 非确定性题不能加入稳健性配对。")
    errors.extend(_validate_tool_contract(task))
    return errors


def load_and_validate_tasks(path: Path = DEFAULT_DATA_PATH) -> TaskValidation:
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            errors.append(f"第 {line_number} 行：不允许空行。")
            continue
        try:
            task = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"第 {line_number} 行：JSON 解析失败：{exc.msg}。")
            continue
        errors.extend(validate_task(task, line_number))
        if isinstance(task, dict):
            records.append(task)

    ids = [task.get("task_id") for task in records]
    questions = [task.get("question") for task in records]
    if len(ids) != len(set(ids)):
        errors.append("task_id 必须全局唯一。")
    if len(questions) != len(set(questions)):
        errors.append("题面必须全局唯一。")
    if len(records) != 60:
        errors.append(f"阶段五任务必须恰好为 60 条，实际为 {len(records)}。")

    for split in SPLITS:
        subset = [task for task in records if task.get("split") == split]
        if len(subset) != 20:
            errors.append(f"{split} 必须为 20 条，实际为 {len(subset)}。")
        expected_topics = Counter({topic: 4 for topic in TOPICS})
        if Counter(task.get("topic") for task in subset) != expected_topics:
            errors.append(f"{split} 的五个主题必须各为 4 条。")
        expected_types = Counter({"deterministic": 10, "concept": 5, "explanation": 5})
        if Counter(task.get("task_type") for task in subset) != expected_types:
            errors.append(f"{split} 的题型必须为 10/5/5。")

    families: dict[str, set[str]] = defaultdict(set)
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in records:
        if isinstance(task.get("task_family"), str) and isinstance(task.get("split"), str):
            families[task["task_family"]].add(task["split"])
        pair_id = task.get("robustness_pair_id")
        if isinstance(pair_id, str):
            pairs[pair_id].append(task)
    if any(len(splits) != 1 for splits in families.values()):
        errors.append("task family 不能跨 development、calibration 与 evaluation。")
    expected_pair_count = 15
    if len(pairs) != expected_pair_count:
        errors.append(f"三个集合必须共包含 {expected_pair_count} 组确定性配对。")
    for pair_id, pair in pairs.items():
        if len(pair) != 2 or {task.get("pair_role") for task in pair} != {"original", "variant"}:
            errors.append(f"{pair_id}: 配对必须恰好包含 original 和 variant。")
            continue
        frozen_fields = ("split", "topic", "answer_type", "reference_value", "absolute_tolerance")
        if any(pair[0].get(field) != pair[1].get(field) for field in frozen_fields):
            errors.append(f"{pair_id}: 原题与变体的精确数学对象不一致。")
        left_tool = pair[0].get("tool_contract") or {}
        right_tool = pair[1].get("tool_contract") or {}
        if left_tool.get("tool_name") != right_tool.get("tool_name") or left_tool.get("tool_args") != right_tool.get("tool_args"):
            errors.append(f"{pair_id}: 原题与变体的工具及参数语义必须一致。")
    eval_pairs = {
        pair_id for pair_id, pair in pairs.items()
        if pair and pair[0].get("split") == "protocol_sealed_evaluation"
    }
    if len(eval_pairs) != 5:
        errors.append("正式 evaluation 必须恰好包含五组稳健性配对。")
    return TaskValidation(records, list(dict.fromkeys(errors)))


def to_model_input(task: dict[str, Any]) -> dict[str, Any]:
    """只返回已公开登记的六个模型可见字段。"""
    return {field: task[field] for field in PUBLIC_FIELDS}


def select_split(records: Iterable[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    if split not in SPLITS:
        raise ValueError(f"未知 split：{split}。")
    return [record for record in records if record["split"] == split]

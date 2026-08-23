"""阶段六任务契约、固定划分与模型输入泄漏边界。

完整 JSONL 同时保存模型可见字段和本地评测字段，但所有提示词都必须通过
``to_model_input`` 构造。这样可以用测试直接证明参考值、概念语法、工具参数和
预期来源没有进入模型上下文。
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "math_tasks_v4.jsonl"
DEFAULT_GRAMMAR_PATH = PROJECT_ROOT / "data" / "concept_grammars_v4.json"
SPLITS = ("development", "calibration", "protocol_sealed_evaluation")
TOPICS = ("algebra", "calculus", "linear_algebra", "probability", "statistics")
TASK_TYPES = ("deterministic", "concept", "explanation")
ANSWER_TYPES = (
    "rational", "decimal", "equation_solution", "symbolic_expression", "boolean", "concept"
)
COMPARISON_DOMAINS = (
    "rational", "decimal", "equation_solution", "symbolic_expression", "boolean", "concept"
)
NUMERIC_POLICIES = (
    "none", "exact_rational", "exact_decimal", "exact_rational_bridge",
    "bounded_decimal_tolerance", "symbolic_equivalence", "equation_solution",
    "boolean", "concept_grammar",
)
PUBLIC_FIELDS = (
    "task_id", "topic", "task_type", "question", "answer_type", "allowed_variables"
)
REQUIRED_FIELDS = {
    *PUBLIC_FIELDS,
    "split", "task_family", "source_note", "reference_value", "comparison_domain",
    "numeric_equivalence_policy", "absolute_tolerance", "concept_grammar_id",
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
class TaskValidationV4:
    records: list[dict[str, Any]]
    grammars: dict[str, dict[str, Any]]
    errors: list[str]

    @property
    def passed(self) -> bool:
        return not self.errors


def _nonempty_strings(value: Any, *, allow_empty: bool = False) -> bool:
    return (
        isinstance(value, list)
        and (allow_empty or bool(value))
        and all(isinstance(item, str) and item.strip() for item in value)
        and len(value) == len(set(value))
    )


def load_concept_grammars(path: Path = DEFAULT_GRAMMAR_PATH) -> tuple[dict[str, dict[str, Any]], list[str]]:
    errors: list[str] = []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {}, [f"概念语法无法读取：{exc}。"]
    if not isinstance(raw, list):
        return {}, ["概念语法顶层必须是列表。"]
    grammars: dict[str, dict[str, Any]] = {}
    required = {
        "grammar_id", "topic", "required_concepts", "forbidden_claims",
        "negation_window", "conflict_rules", "decision_rule", "design_note",
    }
    for index, grammar in enumerate(raw, start=1):
        label = f"第 {index} 个概念语法"
        if not isinstance(grammar, dict) or set(grammar) != required:
            errors.append(f"{label}字段不完整或含未知字段。")
            continue
        grammar_id = grammar["grammar_id"]
        if not isinstance(grammar_id, str) or not grammar_id.strip() or grammar_id in grammars:
            errors.append(f"{label} grammar_id 为空或重复。")
            continue
        if grammar["topic"] not in TOPICS:
            errors.append(f"{grammar_id}: topic 无效。")
        concepts = grammar["required_concepts"]
        if not isinstance(concepts, list) or not concepts:
            errors.append(f"{grammar_id}: required_concepts 不能为空。")
        else:
            concept_ids: set[str] = set()
            for concept in concepts:
                if not isinstance(concept, dict) or set(concept) != {"concept_id", "accepted_forms"}:
                    errors.append(f"{grammar_id}: required concept 字段无效。")
                    continue
                concept_id = concept["concept_id"]
                if not isinstance(concept_id, str) or not concept_id.strip() or concept_id in concept_ids:
                    errors.append(f"{grammar_id}: concept_id 为空或重复。")
                else:
                    concept_ids.add(concept_id)
                if not _nonempty_strings(concept["accepted_forms"]):
                    errors.append(f"{grammar_id}: accepted_forms 必须是无重复非空字符串列表。")
        forbidden = grammar["forbidden_claims"]
        if not isinstance(forbidden, list):
            errors.append(f"{grammar_id}: forbidden_claims 必须是列表。")
        else:
            for claim in forbidden:
                if not isinstance(claim, dict) or set(claim) != {"claim_id", "forms"}:
                    errors.append(f"{grammar_id}: forbidden claim 字段无效。")
                elif not _nonempty_strings(claim["forms"]):
                    errors.append(f"{grammar_id}: forbidden forms 必须是非空字符串列表。")
        if not isinstance(grammar["negation_window"], int) or not 1 <= grammar["negation_window"] <= 20:
            errors.append(f"{grammar_id}: negation_window 必须在 1 到 20 之间。")
        if not isinstance(grammar["conflict_rules"], list):
            errors.append(f"{grammar_id}: conflict_rules 必须是列表。")
        if grammar["decision_rule"] != "all_required_and_no_forbidden":
            errors.append(f"{grammar_id}: decision_rule 无效。")
        if not isinstance(grammar["design_note"], str) or not grammar["design_note"].strip():
            errors.append(f"{grammar_id}: design_note 不能为空。")
        grammars[grammar_id] = grammar
    return grammars, errors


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
        errors.append(f"{task_id}: 确定性题必须明确允许一个工具。")
    if contract["tool_name"] != EXPECTED_TOOL_BY_TOPIC.get(task.get("topic")):
        errors.append(f"{task_id}: 工具名称与主题的冻结路由不一致。")
    if not isinstance(contract["tool_args"], dict) or not contract["tool_args"]:
        errors.append(f"{task_id}: tool_args 必须是非空对象。")
    if contract["expected_evidence_kind"] not in {"symbolic_exact", "numeric_exact"}:
        errors.append(f"{task_id}: expected_evidence_kind 无效。")
    if not isinstance(contract["design_note"], str) or not contract["design_note"].strip():
        errors.append(f"{task_id}: design_note 不能为空。")
    return errors


def validate_task_v4(task: Any, line_number: int, grammars: dict[str, dict[str, Any]]) -> list[str]:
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
    if task["comparison_domain"] not in COMPARISON_DOMAINS:
        errors.append(f"{task_id}: comparison_domain 无效。")
    if task["numeric_equivalence_policy"] not in NUMERIC_POLICIES:
        errors.append(f"{task_id}: numeric_equivalence_policy 无效。")
    for field in ("question", "task_family", "source_note", "reference_value"):
        if not isinstance(task[field], str) or not task[field].strip():
            errors.append(f"{task_id}: {field} 必须是非空字符串。")
    if not _nonempty_strings(task["allowed_variables"], allow_empty=True):
        errors.append(f"{task_id}: allowed_variables 必须是无重复字符串列表。")
    for field in ("expected_source_ids", "expected_evidence_unit_ids"):
        if not _nonempty_strings(task[field]):
            errors.append(f"{task_id}: {field} 必须是无重复非空字符串列表。")
    try:
        tolerance = Decimal(task["absolute_tolerance"])
        if not tolerance.is_finite() or tolerance < 0:
            raise InvalidOperation
    except (InvalidOperation, ValueError, TypeError):
        errors.append(f"{task_id}: absolute_tolerance 必须是有限非负十进制文本。")
    if task["task_type"] == "deterministic":
        if task["answer_type"] == "concept" or task["concept_grammar_id"] is not None:
            errors.append(f"{task_id}: 确定性题不能引用概念语法。")
        if task["comparison_domain"] != task["answer_type"]:
            errors.append(f"{task_id}: 确定性题 comparison_domain 必须与 answer_type 一致。")
    else:
        if task["answer_type"] != "concept" or task["comparison_domain"] != "concept":
            errors.append(f"{task_id}: 概念/解释题必须使用 concept 域。")
        grammar_id = task["concept_grammar_id"]
        if grammar_id not in grammars:
            errors.append(f"{task_id}: concept_grammar_id 未登记。")
        elif grammars[grammar_id]["topic"] != task["topic"]:
            errors.append(f"{task_id}: 概念语法主题不一致。")
        if task["numeric_equivalence_policy"] != "concept_grammar":
            errors.append(f"{task_id}: 概念题必须使用 concept_grammar 策略。")
    pair_id = task["robustness_pair_id"]
    if pair_id is None:
        if task["pair_role"] != "not_applicable":
            errors.append(f"{task_id}: 非配对任务 pair_role 必须为 not_applicable。")
    elif not isinstance(pair_id, str) or not pair_id.strip() or task["pair_role"] not in {"original", "variant"}:
        errors.append(f"{task_id}: 配对任务必须具有有效 pair ID 与角色。")
    errors.extend(_validate_tool_contract(task))
    return errors


def load_and_validate_tasks_v4(
    path: Path = DEFAULT_DATA_PATH,
    grammar_path: Path = DEFAULT_GRAMMAR_PATH,
) -> TaskValidationV4:
    grammars, errors = load_concept_grammars(grammar_path)
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            errors.append(f"第 {line_number} 行：不允许空行。")
            continue
        try:
            task = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"第 {line_number} 行：JSON 解析失败：{exc.msg}。")
            continue
        errors.extend(validate_task_v4(task, line_number, grammars))
        if isinstance(task, dict):
            records.append(task)
    ids = [task.get("task_id") for task in records]
    questions = [task.get("question") for task in records]
    if len(ids) != len(set(ids)):
        errors.append("task_id 必须全局唯一。")
    if len(questions) != len(set(questions)):
        errors.append("题面必须全局唯一。")
    if len(records) != 80:
        errors.append(f"阶段六任务必须恰好为 80 条，实际为 {len(records)}。")
    expected_size = {"development": 30, "calibration": 30, "protocol_sealed_evaluation": 20}
    expected_types = {
        "development": Counter({"deterministic": 10, "concept": 15, "explanation": 5}),
        "calibration": Counter({"deterministic": 10, "concept": 15, "explanation": 5}),
        "protocol_sealed_evaluation": Counter({"deterministic": 10, "concept": 10}),
    }
    for split in SPLITS:
        subset = [task for task in records if task.get("split") == split]
        if len(subset) != expected_size[split]:
            errors.append(f"{split} 数量必须为 {expected_size[split]}，实际为 {len(subset)}。")
        per_topic = expected_size[split] // len(TOPICS)
        if Counter(task.get("topic") for task in subset) != Counter({topic: per_topic for topic in TOPICS}):
            errors.append(f"{split} 的五个主题分布不平衡。")
        if Counter(task.get("task_type") for task in subset) != expected_types[split]:
            errors.append(f"{split} 的题型分布不符合冻结契约。")
    families: dict[str, set[str]] = defaultdict(set)
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in records:
        families[task["task_family"]].add(task["split"])
        if isinstance(task["robustness_pair_id"], str):
            pairs[task["robustness_pair_id"]].append(task)
    if any(len(splits) != 1 for splits in families.values()):
        errors.append("task family 不能跨集合。")
    if len(pairs) != 30:
        errors.append(f"三个集合必须共包含 30 组配对，实际为 {len(pairs)}。")
    for pair_id, pair in pairs.items():
        if len(pair) != 2 or {task.get("pair_role") for task in pair} != {"original", "variant"}:
            errors.append(f"{pair_id}: 必须恰好包含 original 与 variant。")
            continue
        frozen = (
            "split", "topic", "task_type", "answer_type", "reference_value",
            "comparison_domain", "numeric_equivalence_policy", "absolute_tolerance",
            "concept_grammar_id", "expected_source_ids", "expected_evidence_unit_ids",
        )
        if any(pair[0][field] != pair[1][field] for field in frozen):
            errors.append(f"{pair_id}: 原题与变体的冻结数学对象不一致。")
        if pair[0].get("tool_contract") != pair[1].get("tool_contract"):
            left = dict(pair[0].get("tool_contract") or {})
            right = dict(pair[1].get("tool_contract") or {})
            left.pop("task_id", None)
            right.pop("task_id", None)
            if left != right:
                errors.append(f"{pair_id}: 原题与变体的工具语义不一致。")
    eval_pairs = [pair for pair in pairs.values() if pair[0]["split"] == "protocol_sealed_evaluation"]
    if len(eval_pairs) != 10:
        errors.append("正式 evaluation 必须包含十组配对。")
    elif Counter(pair[0]["task_type"] for pair in eval_pairs) != Counter({"deterministic": 5, "concept": 5}):
        errors.append("正式 evaluation 必须包含五组确定性和五组概念配对。")
    return TaskValidationV4(records, grammars, list(dict.fromkeys(errors)))


def to_model_input_v4(task: dict[str, Any]) -> dict[str, Any]:
    return {field: task[field] for field in PUBLIC_FIELDS}


def select_split_v4(records: Iterable[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    if split not in SPLITS:
        raise ValueError(f"未知 split：{split}。")
    return [record for record in records if record["split"] == split]


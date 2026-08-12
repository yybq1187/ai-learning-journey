"""阶段四固定评测集、工具契约和确定性路由。"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from controlled_math_tools import ALLOWED_TOOLS
from structured_output_v2 import VariantV2
from task_data_v2 import DEFAULT_DATA_PATH, load_and_validate_tasks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOOL_CONTRACTS_PATH = PROJECT_ROOT / "data" / "stage4_tool_contracts.json"
FIXED_EVALUATION_NOTE = (
    "这 15 条任务在阶段四设计期间已经可见，因此称为固定评测集，不作为严格盲测泛化证据。"
)
SUCCESS_STATES = (
    "planned", "context_ready", "tool_ready", "request_sent",
    "response_received", "parsed", "evaluated", "logged",
)
FAILURE_STATES = {
    "retrieval_error", "tool_validation_error", "tool_execution_error", "api_error",
    "empty_response", "json_parse_error", "schema_error", "evaluation_error",
}


@dataclass(frozen=True)
class Stage4PlanItem:
    """一项实验由任务和变体唯一决定，工具契约在计划阶段锁定。"""

    task: dict[str, Any]
    variant: VariantV2
    tool_contract: dict[str, Any] | None

    @property
    def key(self) -> tuple[str, str]:
        return self.task["id"], self.variant


@dataclass
class StateTrace:
    """记录单项实验的单向状态转换，不允许循环或跳步。"""

    variant: VariantV2
    states: list[dict[str, str]]

    @classmethod
    def start(cls, variant: VariantV2) -> "StateTrace":
        return cls(variant=variant, states=[{"state": "planned", "detail": "实验项已按冻结矩阵建立。"}])

    def _expected_next(self) -> str:
        sequence = list(SUCCESS_STATES)
        if self.variant != "retrieval_tool_v2":
            sequence.remove("tool_ready")
        current = self.states[-1]["state"]
        if current in FAILURE_STATES or current == "logged":
            raise ValueError(f"状态 {current} 之后不允许继续转换。")
        return sequence[sequence.index(current) + 1]

    def advance(self, state: str, detail: str) -> None:
        expected = self._expected_next()
        if state != expected:
            raise ValueError(f"状态转换不合法：当前期望 {expected}，实际为 {state}。")
        self.states.append({"state": state, "detail": detail})

    def fail(self, state: str, detail: str) -> None:
        if state not in FAILURE_STATES:
            raise ValueError(f"未知失败状态：{state}。")
        if self.states[-1]["state"] in FAILURE_STATES or self.states[-1]["state"] == "logged":
            raise ValueError("终止状态之后不能再次记录失败。")
        self.states.append({"state": state, "detail": detail})


def load_fixed_evaluation_tasks(task_path: Path = DEFAULT_DATA_PATH) -> list[dict[str, Any]]:
    """按原数据顺序加载 15 条 holdout，并重新定位为阶段四固定评测集。"""
    validation = load_and_validate_tasks(task_path)
    if validation.errors:
        raise ValueError("任务数据未通过校验：" + "；".join(validation.errors))
    tasks = [task for task in validation.records if task["split"] == "holdout"]
    if len(tasks) != 15:
        raise ValueError(f"固定评测集必须包含 15 条任务，实际为 {len(tasks)}。")
    if Counter(task["topic"] for task in tasks) != Counter({
        "algebra": 3, "calculus": 3, "linear_algebra": 3,
        "probability": 3, "statistics": 3,
    }):
        raise ValueError("固定评测集必须在五个主题上各包含 3 条任务。")
    if Counter(task["task_type"] for task in tasks) != Counter({
        "deterministic": 5, "concept": 5, "explanation": 5,
    }):
        raise ValueError("固定评测集必须由 5 条确定性题、5 条概念题和 5 条解释题组成。")
    return tasks


def load_and_validate_tool_contracts(
    tasks: list[dict[str, Any]],
    path: Path = DEFAULT_TOOL_CONTRACTS_PATH,
) -> dict[str, dict[str, Any]]:
    """校验契约恰好覆盖固定评测集，且工具适用性与任务类型一致。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("工具契约文件顶层必须是列表。")
    required = {
        "task_id", "tool_applicable", "tool_name", "tool_args",
        "expected_evidence_kind", "design_note",
    }
    contracts: dict[str, dict[str, Any]] = {}
    for index, contract in enumerate(raw, start=1):
        if not isinstance(contract, dict) or set(contract) != required:
            raise ValueError(f"第 {index} 条工具契约字段不完整或含未知字段。")
        task_id = contract["task_id"]
        if not isinstance(task_id, str) or not task_id or task_id in contracts:
            raise ValueError(f"第 {index} 条工具契约的 task_id 无效或重复。")
        if type(contract["tool_applicable"]) is not bool:
            raise ValueError(f"{task_id} 的 tool_applicable 必须是布尔值。")
        if not isinstance(contract["tool_args"], dict):
            raise ValueError(f"{task_id} 的 tool_args 必须是对象。")
        if not isinstance(contract["design_note"], str) or not contract["design_note"].strip():
            raise ValueError(f"{task_id} 的 design_note 不能为空。")
        if contract["tool_applicable"]:
            if contract["tool_name"] not in ALLOWED_TOOLS:
                raise ValueError(f"{task_id} 使用了白名单之外的工具。")
            if contract["expected_evidence_kind"] not in {"symbolic_exact", "numeric_exact"}:
                raise ValueError(f"{task_id} 的证据类型无效。")
        elif contract["tool_name"] is not None or contract["tool_args"] or contract["expected_evidence_kind"] != "not_applicable":
            raise ValueError(f"{task_id} 的不适用契约必须清空工具名和参数。")
        contracts[task_id] = contract

    task_map = {task["id"]: task for task in tasks}
    if set(contracts) != set(task_map):
        raise ValueError("工具契约必须恰好覆盖阶段四固定评测集。")
    applicable = [contract for contract in contracts.values() if contract["tool_applicable"]]
    if len(applicable) != 5 or len({contract["tool_name"] for contract in applicable}) != 5:
        raise ValueError("阶段四必须为 5 条确定性题各配置一个不同的白名单工具。")
    for task_id, task in task_map.items():
        expected = task["task_type"] == "deterministic"
        if contracts[task_id]["tool_applicable"] != expected:
            raise ValueError(f"{task_id} 的工具适用性与题型不一致。")
    return contracts


def build_stage4_plan(
    tasks: list[dict[str, Any]],
    contracts: dict[str, dict[str, Any]],
) -> list[Stage4PlanItem]:
    """固定为确定性题三变体、其余题两变体，共 35 项。"""
    items: list[Stage4PlanItem] = []
    for task in tasks:
        items.append(Stage4PlanItem(task, "baseline_v2", None))
        items.append(Stage4PlanItem(task, "retrieval_v2", None))
        if task["task_type"] == "deterministic":
            items.append(Stage4PlanItem(task, "retrieval_tool_v2", contracts[task["id"]]))
    if len(items) != 35 or len({item.key for item in items}) != 35:
        raise ValueError("阶段四实验矩阵必须恰好包含 35 个唯一实验项。")
    return items

"""阶段五 20 条正式任务、50 项矩阵与单向状态机。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from structured_output_v3 import VariantV3
from task_data_v3 import load_and_validate_tasks


SUCCESS_STATES = (
    "planned", "context_ready", "tool_ready", "request_sent",
    "response_received", "parsed", "evaluated", "logged",
)
FAILURE_STATES = {
    "retrieval_error", "tool_validation_error", "tool_execution_error", "api_error",
    "empty_response", "json_parse_error", "schema_error", "evaluation_error",
}
SEALED_SET_NOTE = (
    "20 条 protocol-sealed evaluation 任务在冻结后才用于正式调用；"
    "它们仍是自编小样本，不等同于外部盲测基准。"
)


@dataclass(frozen=True)
class Stage5PlanItem:
    task: dict[str, Any]
    variant: VariantV3
    tool_contract: dict[str, Any] | None

    @property
    def key(self) -> tuple[str, str]:
        return self.task["task_id"], self.variant


@dataclass
class StateTraceV3:
    variant: VariantV3
    states: list[dict[str, str]]

    @classmethod
    def start(cls, variant: VariantV3) -> "StateTraceV3":
        return cls(variant, [{"state": "planned", "detail": "实验项已按冻结矩阵建立。"}])

    def _expected_next(self) -> str:
        sequence = list(SUCCESS_STATES)
        if self.variant != "retrieval_tool_v3":
            sequence.remove("tool_ready")
        current = self.states[-1]["state"]
        if current in FAILURE_STATES or current == "logged":
            raise ValueError(f"状态 {current} 之后不允许继续转换。")
        return sequence[sequence.index(current) + 1]

    def advance(self, state: str, detail: str) -> None:
        expected = self._expected_next()
        if state != expected:
            raise ValueError(f"状态转换不合法：期望 {expected}，实际为 {state}。")
        self.states.append({"state": state, "detail": detail})

    def fail(self, state: str, detail: str) -> None:
        if state not in FAILURE_STATES:
            raise ValueError(f"未知失败状态：{state}。")
        if self.states[-1]["state"] in FAILURE_STATES or self.states[-1]["state"] == "logged":
            raise ValueError("终止状态之后不能继续记录。")
        self.states.append({"state": state, "detail": detail})


def load_protocol_sealed_tasks() -> list[dict[str, Any]]:
    validation = load_and_validate_tasks()
    if validation.errors:
        raise ValueError("阶段五任务未通过校验：" + "；".join(validation.errors))
    tasks = [task for task in validation.records if task["split"] == "protocol_sealed_evaluation"]
    if len(tasks) != 20:
        raise ValueError("阶段五正式 evaluation 必须恰好包含 20 条任务。")
    if Counter(task["topic"] for task in tasks) != Counter({
        "algebra": 4, "calculus": 4, "linear_algebra": 4, "probability": 4, "statistics": 4,
    }):
        raise ValueError("阶段五正式 evaluation 必须在五个主题上各包含 4 条任务。")
    if Counter(task["task_type"] for task in tasks) != Counter({
        "deterministic": 10, "concept": 5, "explanation": 5,
    }):
        raise ValueError("阶段五正式 evaluation 的题型必须为 10/5/5。")
    return tasks


def build_stage5_plan(tasks: list[dict[str, Any]]) -> list[Stage5PlanItem]:
    items: list[Stage5PlanItem] = []
    for task in tasks:
        items.append(Stage5PlanItem(task, "baseline_v3", None))
        items.append(Stage5PlanItem(task, "retrieval_v3", None))
        if task["task_type"] == "deterministic":
            items.append(Stage5PlanItem(task, "retrieval_tool_v3", task["tool_contract"]))
    counts = Counter(item.variant for item in items)
    if len(items) != 50 or len({item.key for item in items}) != 50:
        raise ValueError("阶段五实验矩阵必须恰好包含 50 个唯一实验项。")
    if counts != Counter({"baseline_v3": 20, "retrieval_v3": 20, "retrieval_tool_v3": 10}):
        raise ValueError("阶段五变体计数必须为 20/20/10。")
    return items

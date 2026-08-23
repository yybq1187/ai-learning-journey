"""阶段六 50 项固定矩阵与确定性状态机。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from task_data_v4 import load_and_validate_tasks_v4, select_split_v4


VariantV4 = Literal["baseline_v4", "retrieval_v4", "retrieval_tool_v4"]
SUCCESS_STATES = ("planned", "context_ready", "tool_ready", "request_sent", "response_received", "parsed", "evaluated", "logged")
FAILURE_STATES = {
    "retrieval_error", "tool_validation_error", "tool_execution_error", "api_error",
    "empty_response", "json_parse_error", "schema_error", "evaluation_error",
}


@dataclass(frozen=True)
class Stage6PlanItem:
    position: int
    task_id: str
    topic: str
    task_type: str
    answer_type: str
    variant: VariantV4
    tool_required: bool

    @property
    def key(self) -> tuple[str, str]:
        return self.task_id, self.variant


@dataclass
class StateTraceV4:
    state: str = "planned"

    def transition(self, target: str) -> None:
        if self.state in FAILURE_STATES or self.state == "logged":
            raise ValueError(f"终态 {self.state} 之后不能继续转换。")
        allowed = {
            "planned": {"context_ready", "retrieval_error"},
            "context_ready": {"tool_ready", "request_sent", "tool_validation_error", "tool_execution_error"},
            "tool_ready": {"request_sent"},
            "request_sent": {"response_received", "api_error", "empty_response"},
            "response_received": {"parsed", "json_parse_error", "schema_error"},
            "parsed": {"evaluated", "evaluation_error"},
            "evaluated": {"logged"},
        }
        if target not in allowed.get(self.state, set()):
            raise ValueError(f"不允许从 {self.state} 跳转到 {target}。")
        self.state = target


def load_stage6_evaluation_tasks() -> list[dict[str, Any]]:
    loaded = load_and_validate_tasks_v4()
    if loaded.errors:
        raise ValueError("阶段六任务未通过校验：" + "；".join(loaded.errors))
    return select_split_v4(loaded.records, "protocol_sealed_evaluation")


def build_stage6_plan(tasks: list[dict[str, Any]] | None = None) -> list[Stage6PlanItem]:
    tasks = tasks or load_stage6_evaluation_tasks()
    items: list[Stage6PlanItem] = []
    position = 0
    for task in tasks:
        variants: tuple[VariantV4, ...] = (
            ("baseline_v4", "retrieval_v4", "retrieval_tool_v4")
            if task["task_type"] == "deterministic"
            else ("baseline_v4", "retrieval_v4")
        )
        for variant in variants:
            position += 1
            items.append(Stage6PlanItem(
                position, task["task_id"], task["topic"], task["task_type"],
                task["answer_type"], variant, variant == "retrieval_tool_v4",
            ))
    if len(items) != 50:
        raise ValueError(f"阶段六正式矩阵必须恰好为 50 项，实际为 {len(items)}。")
    return items

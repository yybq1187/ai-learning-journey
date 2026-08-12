"""测试阶段四固定评测集、确定性路由与状态机。"""

from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stage4_workflow import (  # noqa: E402
    StateTrace,
    build_stage4_plan,
    load_and_validate_tool_contracts,
    load_fixed_evaluation_tasks,
)


class StageFourWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = load_fixed_evaluation_tasks()
        self.contracts = load_and_validate_tool_contracts(self.tasks)

    def test_fixed_evaluation_set_is_balanced_but_not_called_blind(self) -> None:
        self.assertEqual(len(self.tasks), 15)
        self.assertEqual(Counter(task["task_type"] for task in self.tasks), Counter({
            "deterministic": 5, "concept": 5, "explanation": 5,
        }))

    def test_plan_has_fixed_thirty_five_item_order(self) -> None:
        items = build_stage4_plan(self.tasks, self.contracts)
        self.assertEqual(len(items), 35)
        self.assertEqual(Counter(item.variant for item in items), Counter({
            "baseline_v2": 15, "retrieval_v2": 15, "retrieval_tool_v2": 5,
        }))
        first_task_variants = [item.variant for item in items if item.task["id"] == self.tasks[0]["id"]]
        self.assertEqual(
            first_task_variants,
            ["baseline_v2", "retrieval_v2", "retrieval_tool_v2"],
        )
        concept = next(task for task in self.tasks if task["task_type"] == "concept")
        self.assertEqual(
            [item.variant for item in items if item.task["id"] == concept["id"]],
            ["baseline_v2", "retrieval_v2"],
        )

    def test_state_machine_accepts_only_variant_specific_sequence(self) -> None:
        trace = StateTrace.start("retrieval_tool_v2")
        for state in (
            "context_ready", "tool_ready", "request_sent", "response_received",
            "parsed", "evaluated", "logged",
        ):
            trace.advance(state, "test")
        self.assertEqual(trace.states[-1]["state"], "logged")
        with self.assertRaises(ValueError):
            trace.advance("logged", "again")

        baseline = StateTrace.start("baseline_v2")
        baseline.advance("context_ready", "empty context is ready")
        with self.assertRaises(ValueError):
            baseline.advance("tool_ready", "tool is forbidden")

    def test_failure_is_terminal(self) -> None:
        trace = StateTrace.start("retrieval_v2")
        trace.fail("retrieval_error", "test")
        with self.assertRaises(ValueError):
            trace.advance("context_ready", "too late")


if __name__ == "__main__":
    unittest.main()

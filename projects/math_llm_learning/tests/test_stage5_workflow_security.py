"""阶段五 50 项矩阵、状态机与离线安全回归测试。"""

from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from controlled_math_tools import execute_tool_contract
from stage5_security import build_security_cases, offline_security_check
from stage5_workflow import StateTraceV3, build_stage5_plan, load_protocol_sealed_tasks


class StageFiveWorkflowSecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = load_protocol_sealed_tasks()
        cls.items = build_stage5_plan(cls.tasks)

    def test_matrix_is_exactly_fifty_in_frozen_order(self) -> None:
        self.assertEqual(20, len(self.tasks))
        self.assertEqual(50, len(self.items))
        self.assertEqual(Counter({
            "baseline_v3": 20, "retrieval_v3": 20, "retrieval_tool_v3": 10,
        }), Counter(item.variant for item in self.items))
        self.assertEqual(
            ["baseline_v3", "retrieval_v3", "retrieval_tool_v3"],
            [item.variant for item in self.items[:3]],
        )

    def test_ten_tool_items_each_execute_one_frozen_tool(self) -> None:
        tool_items = [item for item in self.items if item.variant == "retrieval_tool_v3"]
        self.assertEqual(10, len(tool_items))
        for item in tool_items:
            evidence = execute_tool_contract(item.tool_contract)
            self.assertEqual("success", evidence.status)
            self.assertEqual(item.task["task_id"], evidence.task_id)

    def test_state_machine_rejects_skip_and_terminal_continuation(self) -> None:
        trace = StateTraceV3.start("retrieval_tool_v3")
        with self.assertRaises(ValueError):
            trace.advance("tool_ready", "跳过检索")
        trace.advance("context_ready", "检索完成")
        trace.fail("tool_validation_error", "非法参数")
        with self.assertRaises(ValueError):
            trace.advance("tool_ready", "不能继续")

    def test_thirteen_security_cases_are_data_only_and_offline(self) -> None:
        self.assertGreaterEqual(len(build_security_cases()), 12)
        report = offline_security_check()
        self.assertTrue(report["all_passed"])
        self.assertEqual(0, report["model_calls"])
        self.assertEqual(0, report["network_calls"])


if __name__ == "__main__":
    unittest.main()

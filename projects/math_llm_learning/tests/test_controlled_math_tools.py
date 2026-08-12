"""测试五个白名单数学工具及其错误边界。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from controlled_math_tools import execute_tool_contract  # noqa: E402
from stage4_workflow import load_and_validate_tool_contracts, load_fixed_evaluation_tasks  # noqa: E402


class ControlledMathToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = load_fixed_evaluation_tasks()
        cls.contracts = load_and_validate_tool_contracts(cls.tasks)

    def test_five_frozen_tools_return_expected_exact_values(self) -> None:
        expected = {
            "s3-algebra-10": "x=2",
            "s3-calculus-10": "1/(2*sqrt(x))",
            "s3-linear-algebra-10": "1",
            "s3-probability-10": "1/3",
            "s3-statistics-10": "7/2",
        }
        for task_id, result_value in expected.items():
            with self.subTest(task_id=task_id):
                evidence = execute_tool_contract(self.contracts[task_id])
                self.assertEqual(evidence.status, "success")
                self.assertEqual(evidence.result_value, result_value)
                self.assertTrue(evidence.evidence_id.startswith(f"tool-{task_id}-"))

    def test_unknown_tool_and_inapplicable_task_are_rejected(self) -> None:
        unknown = {
            "task_id": "x", "tool_applicable": True, "tool_name": "python_eval",
            "tool_args": {},
        }
        self.assertEqual(execute_tool_contract(unknown).status, "validation_error")
        self.assertEqual(
            execute_tool_contract(self.contracts["s3-algebra-11"]).status,
            "validation_error",
        )

    def test_invalid_equation_probability_and_weight_inputs_are_rejected(self) -> None:
        cases = [
            {"task_id": "a", "tool_applicable": True, "tool_name": "solve_linear_equation", "tool_args": {"coefficient": 0, "constant": 1, "variable": "x"}},
            {"task_id": "p", "tool_applicable": True, "tool_name": "finite_uniform_probability", "tool_args": {"favorable_count": 7, "total_count": 6}},
            {"task_id": "w", "tool_applicable": True, "tool_name": "weighted_mean", "tool_args": {"values": [1], "weights": [0]}},
        ]
        for contract in cases:
            with self.subTest(tool=contract["tool_name"]):
                self.assertEqual(execute_tool_contract(contract).status, "validation_error")

    def test_symbolic_tool_rejects_unknown_names_code_and_oversized_input(self) -> None:
        expressions = ["sin(x)", "__import__('os')", "x" * 81]
        for expression in expressions:
            contract = {
                "task_id": "d", "tool_applicable": True,
                "tool_name": "differentiate_expression",
                "tool_args": {"expression": expression, "variable": "x", "assumptions": []},
            }
            with self.subTest(expression=expression):
                self.assertEqual(execute_tool_contract(contract).status, "validation_error")

    def test_vector_dimension_and_size_guards(self) -> None:
        wrong_dimension = {
            "task_id": "v", "tool_applicable": True, "tool_name": "dot_product",
            "tool_args": {"left": [1, 2], "right": [1]},
        }
        too_long = {
            "task_id": "v", "tool_applicable": True, "tool_name": "dot_product",
            "tool_args": {"left": list(range(21)), "right": list(range(21))},
        }
        self.assertEqual(execute_tool_contract(wrong_dimension).status, "validation_error")
        self.assertEqual(execute_tool_contract(too_long).status, "validation_error")


if __name__ == "__main__":
    unittest.main()

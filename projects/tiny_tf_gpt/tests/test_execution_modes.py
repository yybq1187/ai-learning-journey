from __future__ import annotations

import unittest

from tiny_tf_gpt.foundations.execution_modes import execution_modes_report


class ExecutionModesTests(unittest.TestCase):
    def test_eager_and_graph_outputs_and_gradients_match(self) -> None:
        report = execution_modes_report()
        self.assertTrue(report["outputs_equal"])
        self.assertTrue(report["gradients_equal"])
        self.assertEqual(report["eager_output"], [1.0, 1.0, 16.0])
        self.assertEqual(report["eager_gradient"], [-2.0, 2.0, 8.0])

    def test_graph_signature_keeps_batch_dimension_dynamic(self) -> None:
        report = execution_modes_report()
        self.assertEqual(report["graph_input_signature"], [None])


if __name__ == "__main__":
    unittest.main()

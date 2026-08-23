from __future__ import annotations

import unittest

from tiny_tf_gpt.foundations.autodiff_demo import (
    analytic_quadratic_gradients,
    compare_quadratic_gradients,
    train_tiny_linear_regression,
)


class AutodiffDemoTests(unittest.TestCase):
    def test_analytic_gradient_matches_hand_calculation(self) -> None:
        # y=(2*3+1)^2=49，因此 dy/dw=2*7*3=42，dy/db=2*7=14。
        grad_w, grad_b = analytic_quadratic_gradients(w=2.0, b=1.0, x=3.0)
        self.assertEqual(grad_w, 42.0)
        self.assertEqual(grad_b, 14.0)

    def test_autodiff_matches_analytic_gradient(self) -> None:
        result = compare_quadratic_gradients(w=2.0, b=1.0, x=3.0)
        self.assertTrue(result["passed"])
        self.assertLessEqual(result["absolute_differences"]["dy_dw"], 1e-6)
        self.assertLessEqual(result["absolute_differences"]["dy_db"], 1e-6)

    def test_linear_regression_loss_decreases(self) -> None:
        result = train_tiny_linear_regression(steps=160, learning_rate=0.05, seed=7)
        self.assertTrue(result["loss_decreased"])
        self.assertLess(result["final_loss"], result["initial_loss"] * 1e-3)
        self.assertAlmostEqual(result["learned_weight"], 3.0, delta=0.03)
        self.assertAlmostEqual(result["learned_bias"], 2.0, delta=0.01)

    def test_linear_regression_rejects_invalid_steps(self) -> None:
        with self.assertRaises(ValueError):
            train_tiny_linear_regression(steps=0)


if __name__ == "__main__":
    unittest.main()

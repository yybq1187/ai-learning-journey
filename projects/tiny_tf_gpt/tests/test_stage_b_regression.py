from __future__ import annotations

import unittest

from tiny_tf_gpt.data.pipeline import make_regression_split
from tiny_tf_gpt.foundations.linear_regression import (
    parameter_results_close,
    train_minibatch_regression,
)


class StageBRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        split = make_regression_split(sample_count=30, test_stride=5)
        common = {
            "split": split,
            "epochs": 60,
            "batch_size": 7,
            "learning_rate": 0.05,
            "seed": 17,
        }
        cls.manual = train_minibatch_regression(method="manual", **common)
        cls.keras_optimizer = train_minibatch_regression(method="keras_optimizer", **common)

    def test_manual_update_reduces_loss_and_learns_parameters(self) -> None:
        self.assertTrue(self.manual["loss_decreased"])
        self.assertAlmostEqual(self.manual["learned_weight"], 3.0, delta=0.03)
        self.assertAlmostEqual(self.manual["learned_bias"], 2.0, delta=0.02)

    def test_keras_optimizer_reduces_loss(self) -> None:
        self.assertTrue(self.keras_optimizer["loss_decreased"])
        self.assertLess(
            self.keras_optimizer["final_train_loss"],
            self.keras_optimizer["initial_train_loss"] * 1e-3,
        )

    def test_same_seed_gives_same_initial_parameters_and_update_result(self) -> None:
        self.assertEqual(self.manual["initial_weight"], self.keras_optimizer["initial_weight"])
        self.assertEqual(self.manual["initial_bias"], self.keras_optimizer["initial_bias"])
        self.assertTrue(parameter_results_close(self.manual, self.keras_optimizer))

    def test_invalid_method_is_rejected(self) -> None:
        split = make_regression_split(sample_count=20, test_stride=4)
        with self.assertRaises(ValueError):
            train_minibatch_regression(
                split,
                method="unknown",  # type: ignore[arg-type]
                epochs=1,
                batch_size=4,
                learning_rate=0.1,
                seed=1,
            )


if __name__ == "__main__":
    unittest.main()

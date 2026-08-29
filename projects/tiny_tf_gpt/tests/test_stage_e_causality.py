"""阶段 E 数学公式、因果性和 Keras 语义对照测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from tiny_tf_gpt.attention import CausalSelfAttention
from tiny_tf_gpt.experiments.stage_e import load_stage_e_config


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from run_stage_e_attention import (  # noqa: E402
    _build_demo_inputs,
    _formula_check,
    _future_weight_max,
    _keras_semantic_check,
)


class AttentionCausalityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_stage_e_config(ROOT / "configs" / "stage_e_attention.json")

    def test_independent_formula_reference_matches(self) -> None:
        result = _formula_check(self.config.comparison_atol)
        self.assertLessEqual(result["output_max_abs_difference"], 1e-6)
        self.assertLessEqual(result["score_max_abs_difference"], 1e-6)

    def test_future_weights_are_zero_and_rows_sum_to_one(self) -> None:
        layer = CausalSelfAttention(8, 2, seed=1)
        _, scores = layer(
            tf.random.stateless_normal([2, 6, 8], seed=[1, 2]),
            training=False,
            return_attention_scores=True,
        )
        self.assertLessEqual(_future_weight_max(scores.numpy()), 1e-7)
        np.testing.assert_allclose(scores.numpy().sum(axis=-1), 1.0, atol=1e-6)

    def test_changed_future_does_not_change_prefix(self) -> None:
        inputs_a, inputs_b, prefix = _build_demo_inputs(self.config)
        layer = CausalSelfAttention(64, 4, seed=3)
        output_a, scores_a = layer(
            inputs_a, training=False, return_attention_scores=True
        )
        output_b, scores_b = layer(
            inputs_b, training=False, return_attention_scores=True
        )
        np.testing.assert_allclose(
            output_a[:, :prefix].numpy(), output_b[:, :prefix].numpy(), atol=1e-6
        )
        np.testing.assert_allclose(
            scores_a[:, :, :prefix].numpy(),
            scores_b[:, :, :prefix].numpy(),
            atol=1e-6,
        )

    def test_changed_history_can_change_later_output(self) -> None:
        original = tf.ones([1, 5, 8])
        changed = original.numpy()
        changed[:, 0, :] = -5.0
        layer = CausalSelfAttention(8, 2, seed=5)
        first = layer(original, training=False).numpy()
        second = layer(changed, training=False).numpy()
        self.assertGreater(float(np.max(np.abs(first[:, 1:] - second[:, 1:]))), 0.0)

    def test_keras_reference_passes_same_causal_semantics(self) -> None:
        result = _keras_semantic_check(self.config)
        self.assertTrue(result["passed"])
        self.assertEqual(result["output_shape"], [2, 8, 64])
        self.assertEqual(result["attention_shape"], [2, 4, 8, 8])


if __name__ == "__main__":
    unittest.main()

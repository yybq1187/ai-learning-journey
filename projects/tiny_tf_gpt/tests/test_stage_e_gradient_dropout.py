"""阶段 E 梯度、参数更新和 dropout 语义测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from tiny_tf_gpt.attention import CausalSelfAttention


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from run_stage_e_attention import _future_weight_max  # noqa: E402


class GradientAndDropoutTests(unittest.TestCase):
    def setUp(self) -> None:
        tf.keras.utils.set_random_seed(20260829)
        self.inputs = tf.random.stateless_normal([2, 6, 8], seed=[3, 4])
        self.layer = CausalSelfAttention(8, 2, dropout_rate=0.5, seed=11)
        self.layer(self.inputs, training=False)

    def test_all_variables_receive_finite_nonzero_gradients(self) -> None:
        with tf.GradientTape() as tape:
            output = self.layer(self.inputs, training=True)
            loss = tf.reduce_mean(tf.square(output))
        gradients = tape.gradient(loss, self.layer.trainable_variables)
        self.assertTrue(all(gradient is not None for gradient in gradients))
        self.assertTrue(all(np.isfinite(gradient.numpy()).all() for gradient in gradients))
        self.assertTrue(all(float(tf.norm(gradient).numpy()) > 0.0 for gradient in gradients))

    def test_optimizer_step_changes_parameters(self) -> None:
        before = [value.numpy().copy() for value in self.layer.trainable_variables]
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(self.layer(self.inputs, training=True)))
        gradients = tape.gradient(loss, self.layer.trainable_variables)
        tf.keras.optimizers.SGD(1e-3).apply_gradients(
            zip(gradients, self.layer.trainable_variables)
        )
        self.assertTrue(
            any(
                not np.array_equal(old, value.numpy())
                for old, value in zip(before, self.layer.trainable_variables)
            )
        )

    def test_inference_is_deterministic_and_training_uses_dropout(self) -> None:
        inference_a = self.layer(self.inputs, training=False).numpy()
        inference_b = self.layer(self.inputs, training=False).numpy()
        training = self.layer(self.inputs, training=True).numpy()
        np.testing.assert_array_equal(inference_a, inference_b)
        self.assertGreater(float(np.max(np.abs(inference_a - training))), 0.0)

    def test_returned_scores_are_pre_dropout_and_causal(self) -> None:
        _, train_scores = self.layer(self.inputs, training=True, return_attention_scores=True)
        _, eval_scores = self.layer(self.inputs, training=False, return_attention_scores=True)
        np.testing.assert_allclose(train_scores.numpy(), eval_scores.numpy(), atol=1e-7)
        self.assertLessEqual(_future_weight_max(train_scores.numpy()), 1e-7)
        np.testing.assert_allclose(train_scores.numpy().sum(axis=-1), 1.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()

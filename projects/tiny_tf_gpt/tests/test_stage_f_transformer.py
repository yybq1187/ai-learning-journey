"""阶段 F FFN 与 Pre-LN Transformer Block 测试。"""

from __future__ import annotations

import unittest

import numpy as np
import tensorflow as tf

from tiny_tf_gpt.models import FeedForwardNetwork, TransformerBlock


class FeedForwardTests(unittest.TestCase):
    def setUp(self) -> None:
        tf.keras.utils.set_random_seed(101)

    def test_shape_parameter_count_and_bias(self) -> None:
        layer = FeedForwardNetwork(8, 24, dropout_rate=0.1, use_bias=True, seed=1)
        output = layer(tf.ones([2, 5, 8]), training=False)
        self.assertEqual(output.shape, (2, 5, 8))
        self.assertEqual(layer.count_params(), 8 * 24 + 24 + 24 * 8 + 8)
        self.assertEqual(len(layer.trainable_variables), 4)

    def test_exact_gelu_and_output_projection(self) -> None:
        layer = FeedForwardNetwork(2, 3, dropout_rate=0.0, use_bias=False)
        inputs = tf.constant([[[1.0, -1.0]]])
        layer(inputs)
        layer.expand.kernel.assign([[1.0, 0.0, 1.0], [0.0, 1.0, -1.0]])
        layer.contract.kernel.assign([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        hidden = tf.nn.gelu(layer.expand(inputs), approximate=False)
        expected = layer.contract(hidden)
        np.testing.assert_allclose(layer(inputs).numpy(), expected.numpy(), atol=1e-7)

    def test_dropout_training_and_inference(self) -> None:
        layer = FeedForwardNetwork(4, 12, dropout_rate=0.5, seed=2)
        inputs = tf.ones([4, 8, 4])
        inference_a = layer(inputs, training=False).numpy()
        inference_b = layer(inputs, training=False).numpy()
        training = layer(inputs, training=True).numpy()
        np.testing.assert_array_equal(inference_a, inference_b)
        self.assertGreater(float(np.max(np.abs(training - inference_a))), 0.0)

    def test_invalid_constructor_and_input_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FeedForwardNetwork(8, 8)
        with self.assertRaises(ValueError):
            FeedForwardNetwork(8, 16, dropout_rate=1.0)
        layer = FeedForwardNetwork(8, 16)
        with self.assertRaises(TypeError):
            layer(tf.ones([1, 2, 8], tf.int32))


class TransformerBlockTests(unittest.TestCase):
    def setUp(self) -> None:
        tf.keras.utils.set_random_seed(202)

    def test_shape_scores_and_parameter_count(self) -> None:
        block = TransformerBlock(8, 2, 24, seed=3)
        output, scores = block(
            tf.ones([2, 5, 8]), training=False, return_attention_scores=True
        )
        self.assertEqual(output.shape, (2, 5, 8))
        self.assertEqual(scores.shape, (2, 2, 5, 5))
        expected = 4 * 8 * 8 + 4 * 8 + (2 * 8 * 24 + 24 + 8)
        self.assertEqual(block.count_params(), expected)

    def test_call_matches_explicit_pre_ln_order(self) -> None:
        block = TransformerBlock(8, 2, 24, seed=4)
        inputs = tf.random.stateless_normal([2, 5, 8], seed=[4, 5])
        actual = block(inputs, training=False)
        normalized = block.layer_norm_1(inputs)
        attention = block.attention(normalized, training=False)
        first_residual = inputs + block.attention_output_dropout(attention, training=False)
        expected = first_residual + block.feed_forward(
            block.layer_norm_2(first_residual), training=False
        )
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-6)

    def test_zero_sublayers_leave_residual_identity(self) -> None:
        block = TransformerBlock(8, 2, 24, seed=5)
        inputs = tf.random.stateless_normal([1, 4, 8], seed=[5, 6])
        block(inputs)
        for variable in block.attention.trainable_variables + block.feed_forward.trainable_variables:
            variable.assign(tf.zeros_like(variable))
        np.testing.assert_allclose(block(inputs).numpy(), inputs.numpy(), atol=1e-7)

    def test_serialization_round_trip(self) -> None:
        block = TransformerBlock(8, 2, 24, seed=6)
        block(tf.ones([1, 2, 8]))
        restored = tf.keras.utils.deserialize_keras_object(
            tf.keras.utils.serialize_keras_object(block)
        )
        self.assertIsInstance(restored, TransformerBlock)
        self.assertEqual(restored.get_config()["d_ff"], 24)


if __name__ == "__main__":
    unittest.main()

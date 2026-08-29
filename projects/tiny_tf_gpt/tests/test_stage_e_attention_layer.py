"""阶段 E 注意力层形状、mask、输入和序列化测试。"""

from __future__ import annotations

import unittest

import numpy as np
import tensorflow as tf

from tiny_tf_gpt.attention import CausalSelfAttention, build_causal_mask


class CausalMaskTests(unittest.TestCase):
    def test_length_one_mask(self) -> None:
        np.testing.assert_array_equal(
            build_causal_mask(1).numpy(), np.asarray([[[[True]]]])
        )

    def test_length_four_mask_has_correct_direction(self) -> None:
        expected = np.tril(np.ones((4, 4), dtype=bool))[None, None]
        np.testing.assert_array_equal(build_causal_mask(4).numpy(), expected)

    def test_invalid_mask_lengths_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            build_causal_mask(True)
        with self.assertRaises(TypeError):
            build_causal_mask(2.5)
        with self.assertRaises(tf.errors.InvalidArgumentError):
            build_causal_mask(0)


class AttentionLayerTests(unittest.TestCase):
    def setUp(self) -> None:
        tf.keras.utils.set_random_seed(20260829)
        self.layer = CausalSelfAttention(8, 2, dropout_rate=0.1, seed=7)

    def test_output_score_shapes_and_parameter_count(self) -> None:
        output, scores = self.layer(
            tf.ones([3, 5, 8]), training=False, return_attention_scores=True
        )
        self.assertEqual(output.shape, (3, 5, 8))
        self.assertEqual(scores.shape, (3, 2, 5, 5))
        self.assertEqual(self.layer.count_params(), 4 * 8 * 8)

    def test_dynamic_batch_and_sequence_lengths(self) -> None:
        @tf.function(input_signature=[tf.TensorSpec([None, None, 8], tf.float32)])
        def forward(values: tf.Tensor) -> tf.Tensor:
            return self.layer(values, training=False)

        self.assertEqual(forward(tf.ones([1, 2, 8])).shape, (1, 2, 8))
        self.assertEqual(forward(tf.ones([4, 7, 8])).shape, (4, 7, 8))

    def test_unknown_feature_dimension_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.layer.build(tf.TensorShape([None, None, None]))

    def test_integer_wrong_rank_and_wrong_channel_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.layer(tf.ones([1, 2, 8], dtype=tf.int32))
        with self.assertRaises(ValueError):
            self.layer(tf.ones([2, 8]))
        with self.assertRaises(ValueError):
            self.layer(tf.ones([1, 2, 7]))

    def test_empty_and_nonfinite_inputs_are_rejected(self) -> None:
        with self.assertRaises(tf.errors.InvalidArgumentError):
            self.layer(tf.zeros([1, 0, 8]))
        bad = tf.zeros([1, 2, 8]).numpy()
        bad[0, 0, 0] = np.nan
        with self.assertRaises(tf.errors.InvalidArgumentError):
            self.layer(bad)

    def test_constructor_validation(self) -> None:
        with self.assertRaises(ValueError):
            CausalSelfAttention(7, 2)
        with self.assertRaises(ValueError):
            CausalSelfAttention(8, 2, dropout_rate=1.0)
        with self.assertRaises(TypeError):
            CausalSelfAttention(True, 1)

    def test_keras_serialization_round_trip(self) -> None:
        self.layer(tf.ones([1, 2, 8]))
        serialized = tf.keras.layers.serialize(self.layer)
        restored = tf.keras.layers.deserialize(serialized)
        self.assertIsInstance(restored, CausalSelfAttention)
        self.assertEqual(restored.get_config()["d_model"], 8)
        self.assertEqual(restored.get_config()["num_heads"], 2)


if __name__ == "__main__":
    unittest.main()

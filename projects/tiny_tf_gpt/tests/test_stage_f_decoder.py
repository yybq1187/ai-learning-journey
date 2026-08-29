"""阶段 F 完整字符级 decoder-only GPT 接口测试。"""

from __future__ import annotations

import unittest

import numpy as np
import tensorflow as tf

from tiny_tf_gpt.models import CharacterDecoderOnlyGPT


def small_model(**overrides) -> CharacterDecoderOnlyGPT:
    values = {
        "vocabulary_size": 11,
        "context_length": 8,
        "d_model": 8,
        "num_heads": 2,
        "num_layers": 2,
        "d_ff": 24,
        "embedding_dropout_rate": 0.1,
        "attention_dropout_rate": 0.1,
        "residual_dropout_rate": 0.1,
        "seed": 7,
    }
    values.update(overrides)
    return CharacterDecoderOnlyGPT(**values)


class DecoderModelTests(unittest.TestCase):
    def setUp(self) -> None:
        tf.keras.utils.set_random_seed(303)

    def test_output_and_all_attention_shapes(self) -> None:
        model = small_model()
        logits, scores = model(
            tf.constant([[1, 2, 3], [4, 5, 6]]), return_attention_scores=True
        )
        self.assertEqual(logits.shape, (2, 3, 11))
        self.assertEqual(len(scores), 2)
        self.assertTrue(all(score.shape == (2, 2, 3, 3) for score in scores))

    def test_dynamic_batch_and_length_one_or_maximum(self) -> None:
        model = small_model()

        @tf.function(input_signature=[tf.TensorSpec([None, None], tf.int32)])
        def forward(ids: tf.Tensor) -> tf.Tensor:
            return model(ids, training=False)

        self.assertEqual(forward(tf.ones([1, 1], tf.int32)).shape, (1, 1, 11))
        self.assertEqual(forward(tf.ones([3, 8], tf.int32)).shape, (3, 8, 11))

    def test_position_embedding_changes_same_token_representation(self) -> None:
        model = small_model()
        token, position, combined = model.embedding_components(tf.constant([[2, 2]]))
        np.testing.assert_array_equal(token[:, 0].numpy(), token[:, 1].numpy())
        self.assertGreater(float(np.max(np.abs(position[0] - position[1]))), 0.0)
        self.assertGreater(float(np.max(np.abs(combined[:, 0] - combined[:, 1]))), 0.0)

    def test_embedding_inspection_before_full_call_is_safe(self) -> None:
        model = small_model()
        model.embedding_components(tf.constant([[1, 2, 3]]))
        self.assertEqual(model(tf.constant([[1, 2, 3]])).shape, (1, 3, 11))

    def test_invalid_input_ids_are_rejected(self) -> None:
        model = small_model()
        with self.assertRaises(TypeError):
            model(tf.ones([1, 2], tf.float32))
        with self.assertRaises(ValueError):
            model(tf.ones([2], tf.int32))
        for values in (
            tf.zeros([0, 2], tf.int32),
            tf.zeros([1, 0], tf.int32),
            -tf.ones([1, 2], tf.int32),
            tf.fill([1, 2], 11),
            tf.zeros([1, 9], tf.int32),
        ):
            with self.assertRaises(tf.errors.InvalidArgumentError):
                model(values)

    def test_constructor_rejects_invalid_architecture(self) -> None:
        with self.assertRaises(ValueError):
            small_model(num_heads=3)
        with self.assertRaises(ValueError):
            small_model(d_ff=8)
        with self.assertRaises(ValueError):
            small_model(tie_token_embeddings=True)

    def test_project_parameter_count_is_exact(self) -> None:
        model = CharacterDecoderOnlyGPT(
            vocabulary_size=66,
            context_length=128,
            d_model=128,
            num_heads=4,
            num_layers=4,
            d_ff=512,
            embedding_dropout_rate=0.1,
            attention_dropout_rate=0.1,
            residual_dropout_rate=0.1,
            seed=20260829,
        )
        model(tf.zeros([1, 2], tf.int32))
        self.assertEqual(model.count_params(), 824_576)
        self.assertEqual(model.expected_parameter_count, 824_576)
        self.assertEqual(len(model.trainable_variables), 53)


if __name__ == "__main__":
    unittest.main()

"""阶段 D 字符 Bigram 模型测试。"""

from __future__ import annotations

import unittest

import numpy as np
import tensorflow as tf

from tiny_tf_gpt.models.bigram import BigramLanguageModel


class BigramModelTests(unittest.TestCase):
    def test_output_shape_and_parameter_count(self) -> None:
        model = BigramLanguageModel(5)
        logits = model(tf.constant([[0, 1, 2], [3, 4, 0]], tf.int32))
        self.assertEqual(logits.shape.as_list(), [2, 3, 5])
        self.assertEqual(model.count_params(), 25)
        self.assertEqual(model.expected_parameter_count, 25)

    def test_zero_initialization_is_uniform_logits(self) -> None:
        model = BigramLanguageModel(4)
        logits = model(tf.constant([[0, 1]], tf.int32)).numpy()
        np.testing.assert_array_equal(logits, np.zeros((1, 2, 4)))
        np.testing.assert_allclose(tf.nn.softmax(logits).numpy(), 0.25)

    def test_same_current_character_has_same_logits(self) -> None:
        model = BigramLanguageModel(4, zero_initialize=False)
        logits = model(tf.constant([[1, 2, 1]], tf.int32)).numpy()
        np.testing.assert_array_equal(logits[0, 0], logits[0, 2])

    def test_changing_other_context_does_not_change_position_logits(self) -> None:
        model = BigramLanguageModel(4, zero_initialize=False)
        first = model(tf.constant([[0, 2, 3]], tf.int32)).numpy()[0, 1]
        second = model(tf.constant([[1, 2, 0]], tf.int32)).numpy()[0, 1]
        np.testing.assert_array_equal(first, second)

    def test_float_input_is_rejected(self) -> None:
        model = BigramLanguageModel(4)
        with self.assertRaisesRegex(TypeError, "整数"):
            model(tf.constant([[1.0]], tf.float32))

    def test_negative_and_out_of_range_ids_are_rejected(self) -> None:
        model = BigramLanguageModel(4)
        with self.assertRaises(tf.errors.InvalidArgumentError):
            model(tf.constant([[-1]], tf.int32))
        with self.assertRaises(tf.errors.InvalidArgumentError):
            model(tf.constant([[4]], tf.int32))

    def test_next_token_logits_accepts_scalar(self) -> None:
        model = BigramLanguageModel(4)
        self.assertEqual(model.next_token_logits(tf.constant(2)).shape.as_list(), [1, 4])


if __name__ == "__main__":
    unittest.main()

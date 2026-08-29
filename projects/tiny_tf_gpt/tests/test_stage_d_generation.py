"""阶段 D greedy、temperature 与 stateless 生成测试。"""

from __future__ import annotations

import unittest

import numpy as np
import tensorflow as tf

from tiny_tf_gpt.generation.character_sampling import choose_next_token, generate_token_ids
from tiny_tf_gpt.models.bigram import BigramLanguageModel


class GenerationTests(unittest.TestCase):
    def test_greedy_chooses_largest_logit(self) -> None:
        self.assertEqual(choose_next_token(tf.constant([0.0, 3.0, 1.0]), temperature=0, seed=(1, 2)), 1)

    def test_invalid_temperature_is_rejected(self) -> None:
        for value in (-1.0, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "有限非负"):
                choose_next_token(tf.constant([0.0, 1.0]), temperature=value, seed=(1, 2))

    def test_same_stateless_seed_has_same_sample(self) -> None:
        logits = tf.constant([0.0, 0.0, 0.0])
        first = choose_next_token(logits, temperature=1.0, seed=(7, 11))
        second = choose_next_token(logits, temperature=1.0, seed=(7, 11))
        self.assertEqual(first, second)

    def test_generation_length_and_ids(self) -> None:
        model = BigramLanguageModel(3)
        model(tf.constant([[0]], tf.int32))
        weights = np.array([[0, 5, 0], [0, 0, 5], [5, 0, 0]], dtype=np.float32)
        model.transition_logits.embeddings.assign(weights)
        result = generate_token_ids(
            model, [0], max_new_tokens=5, temperature=0, base_seed=1
        )
        self.assertEqual(result, (0, 1, 2, 0, 1, 2))

    def test_empty_and_out_of_range_prompt_are_rejected(self) -> None:
        model = BigramLanguageModel(3)
        with self.assertRaisesRegex(ValueError, "不能为空"):
            generate_token_ids(model, [], max_new_tokens=1, temperature=0, base_seed=1)
        with self.assertRaisesRegex(ValueError, "词表"):
            generate_token_ids(model, [3], max_new_tokens=1, temperature=0, base_seed=1)

    def test_generation_does_not_modify_weights(self) -> None:
        model = BigramLanguageModel(3)
        model(tf.constant([[0]], tf.int32))
        before = model.get_weights()[0].copy()
        generate_token_ids(model, [0], max_new_tokens=3, temperature=1.0, base_seed=9)
        np.testing.assert_array_equal(before, model.get_weights()[0])


if __name__ == "__main__":
    unittest.main()

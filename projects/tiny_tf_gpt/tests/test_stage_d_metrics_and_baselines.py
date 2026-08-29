"""阶段 D 交叉熵、困惑度和 Count Bigram 测试。"""

from __future__ import annotations

import math
import unittest

import numpy as np
import tensorflow as tf

from tiny_tf_gpt.baselines.count_bigram import (
    evaluate_count_bigram,
    fit_count_bigram,
    gather_count_logits,
)
from tiny_tf_gpt.training.language_model_metrics import (
    metrics_from_totals,
    perplexity_from_loss,
    token_loss_values,
)


class MetricTests(unittest.TestCase):
    def test_uniform_logits_have_log_v_loss(self) -> None:
        targets = tf.constant([[0, 1, 2]], tf.int32)
        logits = tf.zeros([1, 3, 3])
        loss = float(tf.reduce_mean(token_loss_values(targets, logits)).numpy())
        self.assertAlmostEqual(loss, math.log(3), places=6)

    def test_non_integer_targets_are_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "整数"):
            token_loss_values(tf.constant([[0.0]]), tf.zeros([1, 1, 2]))

    def test_mismatched_shapes_are_rejected(self) -> None:
        with self.assertRaises(tf.errors.InvalidArgumentError):
            token_loss_values(tf.constant([[0, 1]]), tf.zeros([1, 1, 2]))

    def test_perplexity_is_exp_loss(self) -> None:
        self.assertAlmostEqual(perplexity_from_loss(math.log(7)), 7.0)
        with self.assertRaisesRegex(ValueError, "有限"):
            perplexity_from_loss(float("nan"))

    def test_metrics_are_weighted_by_token_count(self) -> None:
        metrics = metrics_from_totals(loss_sum=8.0, correct_count=3, token_count=4)
        self.assertEqual(metrics.loss, 2.0)
        self.assertEqual(metrics.token_accuracy, 0.75)


class CountBigramTests(unittest.TestCase):
    def test_known_transition_counts(self) -> None:
        model = fit_count_bigram([0, 1, 0, 1, 2], vocabulary_size=3, alpha=1.0)
        np.testing.assert_array_equal(model.counts, [[0, 2, 0], [1, 0, 1], [0, 0, 0]])

    def test_smoothed_rows_sum_to_one(self) -> None:
        model = fit_count_bigram([0, 1, 0], vocabulary_size=3, alpha=1.0)
        np.testing.assert_allclose(np.exp(model.log_probabilities).sum(axis=1), 1.0)

    def test_invalid_alpha_and_token_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "alpha"):
            fit_count_bigram([0, 1], vocabulary_size=2, alpha=0)
        with self.assertRaisesRegex(ValueError, "词表"):
            fit_count_bigram([0, 2], vocabulary_size=2, alpha=1)

    def test_gather_shape(self) -> None:
        model = fit_count_bigram([0, 1, 0], vocabulary_size=2, alpha=1.0)
        self.assertEqual(gather_count_logits(model, np.array([[0, 1]])).shape, (1, 2, 2))

    def test_evaluation_returns_finite_metrics(self) -> None:
        model = fit_count_bigram([0, 1, 0, 1], vocabulary_size=2, alpha=1.0)
        metrics = evaluate_count_bigram(model, np.array([[0, 1]]), np.array([[1, 0]]))
        self.assertTrue(math.isfinite(metrics.loss))
        self.assertEqual(metrics.token_count, 2)


if __name__ == "__main__":
    unittest.main()

"""阶段 D 显式训练、验证不更新与 checkpoint 恢复测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from tiny_tf_gpt.models.bigram import BigramLanguageModel
from tiny_tf_gpt.training.bigram_trainer import evaluate_dataset, train_bigram, train_step


def _dataset() -> tf.data.Dataset:
    inputs = np.tile(np.array([[0, 1, 0, 1]], np.int32), (16, 1))
    targets = np.tile(np.array([[1, 0, 1, 0]], np.int32), (16, 1))
    return tf.data.Dataset.from_tensor_slices((inputs, targets)).batch(4)


class TrainingTests(unittest.TestCase):
    def test_one_step_has_finite_gradient_and_changes_weights(self) -> None:
        model = BigramLanguageModel(2)
        model(tf.constant([[0]], tf.int32))
        optimizer = tf.keras.optimizers.Adam(0.05)
        inputs, targets = next(iter(_dataset()))
        before = model.get_weights()[0].copy()
        result = train_step(model, optimizer, inputs, targets, tf.constant(1.0))
        self.assertTrue(np.isfinite(float(result[0].numpy())))
        self.assertGreater(float(result[3].numpy()), 0)
        self.assertFalse(np.array_equal(before, model.get_weights()[0]))

    def test_evaluation_does_not_modify_weights(self) -> None:
        model = BigramLanguageModel(2)
        model(tf.constant([[0]], tf.int32))
        before = model.get_weights()[0].copy()
        metrics = evaluate_dataset(model, _dataset())
        self.assertGreater(metrics.loss, 0)
        np.testing.assert_array_equal(before, model.get_weights()[0])

    def test_training_reduces_loss_and_restores_checkpoint(self) -> None:
        model = BigramLanguageModel(2)
        model(tf.constant([[0]], tf.int32))
        initial = evaluate_dataset(model, _dataset()).loss
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.weights.h5"
            result = train_bigram(
                model,
                tf.keras.optimizers.Adam(0.05),
                _dataset(),
                _dataset(),
                max_epochs=4,
                clip_norm=1.0,
                patience=2,
                min_delta=1e-5,
                checkpoint_path=path,
                checkpoint_relative_path="ignored/best.weights.h5",
            )
            restored = BigramLanguageModel(2)
            restored(tf.constant([[0]], tf.int32))
            restored.load_weights(path)
            self.assertLess(evaluate_dataset(restored, _dataset()).loss, initial)
            self.assertTrue(path.exists())
            self.assertGreaterEqual(result.best_epoch, 1)


if __name__ == "__main__":
    unittest.main()

"""阶段 F 完整模型因果性、梯度、dropout 和序列化测试。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from tiny_tf_gpt.models import CharacterDecoderOnlyGPT


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from run_stage_f_decoder import build_public_plan  # noqa: E402
from tiny_tf_gpt.experiments.stage_f import load_stage_f_config  # noqa: E402


def model() -> CharacterDecoderOnlyGPT:
    return CharacterDecoderOnlyGPT(
        vocabulary_size=13,
        context_length=8,
        d_model=8,
        num_heads=2,
        num_layers=2,
        d_ff=24,
        embedding_dropout_rate=0.2,
        attention_dropout_rate=0.2,
        residual_dropout_rate=0.2,
        seed=11,
    )


class StageFVerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        tf.keras.utils.set_random_seed(404)

    def test_future_changes_do_not_change_prefix_logits_or_scores(self) -> None:
        decoder = model()
        first = tf.constant([[1, 2, 3, 4, 5, 6]])
        second = tf.constant([[1, 2, 3, 10, 11, 12]])
        logits_a, scores_a = decoder(first, return_attention_scores=True)
        logits_b, scores_b = decoder(second, return_attention_scores=True)
        np.testing.assert_allclose(logits_a[:, :3], logits_b[:, :3], atol=1e-6)
        for a, b in zip(scores_a, scores_b, strict=True):
            np.testing.assert_allclose(a[:, :, :3], b[:, :, :3], atol=1e-6)
            values = a.numpy()
            future = np.triu(np.ones((6, 6), dtype=bool), k=1)
            self.assertLessEqual(float(np.max(values[..., future])), 1e-7)
            np.testing.assert_allclose(values.sum(axis=-1), 1.0, atol=1e-6)

    def test_all_variables_receive_finite_nonzero_gradients_without_update(self) -> None:
        decoder = model()
        ids = tf.constant([[1, 2, 3, 4], [5, 6, 7, 8]])
        targets = (ids + 1) % 13
        decoder(ids)
        before = [variable.numpy().copy() for variable in decoder.trainable_variables]
        with tf.GradientTape() as tape:
            logits = decoder(ids, training=False)
            loss = tf.reduce_mean(
                tf.keras.losses.sparse_categorical_crossentropy(
                    targets, logits, from_logits=True
                )
            )
        gradients = tape.gradient(loss, decoder.trainable_variables)
        self.assertEqual(len(gradients), len(decoder.trainable_variables))
        for gradient in gradients:
            self.assertIsNotNone(gradient)
            values = gradient.values if isinstance(gradient, tf.IndexedSlices) else gradient
            self.assertTrue(bool(tf.reduce_all(tf.math.is_finite(values)).numpy()))
            self.assertGreater(float(tf.linalg.global_norm([values]).numpy()), 0.0)
        for previous, variable in zip(before, decoder.trainable_variables, strict=True):
            np.testing.assert_array_equal(previous, variable.numpy())

    def test_dropout_training_and_inference_modes(self) -> None:
        decoder = model()
        ids = tf.constant([[1, 2, 3, 4], [5, 6, 7, 8]])
        inference_a = decoder(ids, training=False).numpy()
        inference_b = decoder(ids, training=False).numpy()
        training_a = decoder(ids, training=True).numpy()
        training_b = decoder(ids, training=True).numpy()
        np.testing.assert_array_equal(inference_a, inference_b)
        self.assertGreater(float(np.max(np.abs(training_a - training_b))), 0.0)

    def test_memory_and_temporary_file_round_trip(self) -> None:
        decoder = model()
        ids = tf.constant([[1, 2, 3, 4]])
        expected = decoder(ids, training=False).numpy()
        restored = tf.keras.utils.deserialize_keras_object(
            tf.keras.utils.serialize_keras_object(decoder)
        )
        restored(ids)
        restored.set_weights(decoder.get_weights())
        np.testing.assert_allclose(restored(ids).numpy(), expected, atol=1e-6)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.keras"
            decoder.save(path)
            loaded = tf.keras.models.load_model(path)
            np.testing.assert_allclose(loaded(ids).numpy(), expected, atol=1e-6)

    def test_dry_run_plan_has_no_model_or_data_initialization(self) -> None:
        config = load_stage_f_config(ROOT / "configs" / "stage_f_decoder.json")
        plan = build_public_plan(config)
        self.assertEqual(plan["expected_parameter_count"], 824_576)
        self.assertFalse(plan["model_initialized"])
        self.assertFalse(plan["data_split_read"])
        self.assertFalse(plan["language_model_training_initialized"])


if __name__ == "__main__":
    unittest.main()

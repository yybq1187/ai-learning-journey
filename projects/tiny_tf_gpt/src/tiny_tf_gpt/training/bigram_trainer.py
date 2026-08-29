"""字符 Bigram 的显式 GradientTape 训练、验证和 checkpoint 选择。"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import tensorflow as tf

from tiny_tf_gpt.models.bigram import BigramLanguageModel
from tiny_tf_gpt.training.language_model_metrics import (
    LanguageModelMetrics,
    metrics_from_totals,
    token_loss_values,
)


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train: dict[str, float | int]
    validation: dict[str, float | int]
    mean_gradient_norm: float
    max_gradient_norm: float
    clipped_step_count: int
    elapsed_seconds: float
    checkpoint_saved: bool


@dataclass(frozen=True)
class TrainingResult:
    history: tuple[EpochRecord, ...]
    best_epoch: int
    best_validation_loss: float
    stopped_early: bool
    total_training_seconds: float
    checkpoint_relative_path: str


def train_step(
    model: BigramLanguageModel,
    optimizer: tf.keras.optimizers.Optimizer,
    inputs: tf.Tensor,
    targets: tf.Tensor,
    clip_norm: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    """完成一次前向、求导、有限性检查、global-norm 裁剪和参数更新。"""

    with tf.GradientTape() as tape:
        logits = model(inputs, training=True)
        losses = token_loss_values(targets, logits)
        mean_loss = tf.reduce_mean(losses)
    gradients = tape.gradient(mean_loss, model.trainable_variables)
    for gradient in gradients:
        if gradient is None:
            raise ValueError("模型变量缺少梯度。")
        tf.debugging.assert_all_finite(gradient, "梯度包含 NaN 或 Infinity。")
    tf.debugging.assert_all_finite(mean_loss, "训练损失包含 NaN 或 Infinity。")
    gradient_norm = tf.linalg.global_norm(gradients)
    clipped_gradients, _ = tf.clip_by_global_norm(gradients, clip_norm)
    optimizer.apply_gradients(zip(clipped_gradients, model.trainable_variables))
    predictions = tf.argmax(logits, axis=-1, output_type=targets.dtype)
    return (
        tf.reduce_sum(losses),
        tf.reduce_sum(tf.cast(tf.equal(predictions, targets), tf.int64)),
        tf.size(targets, out_type=tf.int64),
        gradient_norm,
        tf.cast(gradient_norm > clip_norm, tf.int64),
    )


# Eager 版本用于逐步调试和单元测试；正式训练在优化器变量预先建立后使用同一
# 函数的图模式包装，避免 Keras 在 tf.function 内首次创建 Adam slot 变量。
compiled_train_step = tf.function(train_step, reduce_retracing=True)


def evaluate_dataset(model: BigramLanguageModel, dataset: Iterable[tuple[tf.Tensor, tf.Tensor]]) -> LanguageModelMetrics:
    """在不创建梯度的情况下按 token 数汇总数据集指标。"""

    loss_sum = 0.0
    correct_count = 0
    token_count = 0
    for inputs, targets in dataset:
        logits = model(inputs, training=False)
        losses = token_loss_values(targets, logits)
        tf.debugging.assert_all_finite(losses, "评估损失包含 NaN 或 Infinity。")
        predictions = tf.argmax(logits, axis=-1, output_type=targets.dtype)
        loss_sum += float(tf.reduce_sum(losses).numpy())
        correct_count += int(tf.reduce_sum(tf.cast(predictions == targets, tf.int64)).numpy())
        token_count += int(tf.size(targets).numpy())
    return metrics_from_totals(
        loss_sum=loss_sum,
        correct_count=correct_count,
        token_count=token_count,
    )


def train_bigram(
    model: BigramLanguageModel,
    optimizer: tf.keras.optimizers.Optimizer,
    train_dataset: Iterable[tuple[tf.Tensor, tf.Tensor]],
    validation_dataset: Iterable[tuple[tf.Tensor, tf.Tensor]],
    *,
    max_epochs: int,
    clip_norm: float,
    patience: int,
    min_delta: float,
    checkpoint_path: Path,
    checkpoint_relative_path: str,
) -> TrainingResult:
    """以 validation loss 选择唯一最佳权重，不读取测试集。"""

    if max_epochs < 1 or patience < 1 or min_delta <= 0 or clip_norm <= 0:
        raise ValueError("训练 epoch、patience、min_delta 和 clip_norm 必须为正。")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if not optimizer.built:
        optimizer.build(model.trainable_variables)
    best_loss = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[EpochRecord] = []
    training_started = time.perf_counter()
    stopped_early = False

    for epoch in range(1, max_epochs + 1):
        epoch_started = time.perf_counter()
        loss_sum = 0.0
        correct_count = 0
        token_count = 0
        norms: list[float] = []
        clipped_steps = 0
        for inputs, targets in train_dataset:
            batch_loss, batch_correct, batch_tokens, norm, clipped = compiled_train_step(
                model,
                optimizer,
                inputs,
                targets,
                tf.constant(clip_norm, dtype=tf.float32),
            )
            loss_sum += float(batch_loss.numpy())
            correct_count += int(batch_correct.numpy())
            token_count += int(batch_tokens.numpy())
            norms.append(float(norm.numpy()))
            clipped_steps += int(clipped.numpy())
        train_metrics = metrics_from_totals(
            loss_sum=loss_sum,
            correct_count=correct_count,
            token_count=token_count,
        )
        validation_metrics = evaluate_dataset(model, validation_dataset)
        improved = validation_metrics.loss < best_loss - min_delta
        if improved:
            best_loss = validation_metrics.loss
            best_epoch = epoch
            epochs_without_improvement = 0
            model.save_weights(checkpoint_path)
        else:
            epochs_without_improvement += 1
        history.append(
            EpochRecord(
                epoch=epoch,
                train=asdict(train_metrics),
                validation=asdict(validation_metrics),
                mean_gradient_norm=sum(norms) / len(norms),
                max_gradient_norm=max(norms),
                clipped_step_count=clipped_steps,
                elapsed_seconds=time.perf_counter() - epoch_started,
                checkpoint_saved=improved,
            )
        )
        if epochs_without_improvement >= patience:
            stopped_early = True
            break
    if best_epoch == 0 or not checkpoint_path.exists():
        raise RuntimeError("训练结束后没有得到有效 checkpoint。")
    return TrainingResult(
        history=tuple(history),
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        stopped_early=stopped_early,
        total_training_seconds=time.perf_counter() - training_started,
        checkpoint_relative_path=checkpoint_relative_path,
    )

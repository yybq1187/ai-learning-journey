"""比较手工梯度更新与 Keras 优化器的 mini-batch 线性回归。"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import tensorflow as tf

from tiny_tf_gpt.data.pipeline import RegressionSplit, build_dataset
from tiny_tf_gpt.reproducibility import set_global_seed


UpdateMethod = Literal["manual", "keras_optimizer"]


def _mean_squared_error(
    features: tf.Tensor,
    labels: tf.Tensor,
    weight: tf.Variable,
    bias: tf.Variable,
) -> tf.Tensor:
    predictions = tf.matmul(features, weight) + bias
    return tf.reduce_mean(tf.square(predictions - labels))


def train_minibatch_regression(
    split: RegressionSplit,
    *,
    method: UpdateMethod,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> dict[str, Any]:
    """用相同初始化和数据顺序比较两种参数更新写法。

    `manual` 直接调用 `assign_sub`；`keras_optimizer` 使用 SGD 的
    `apply_gradients`。两条路径共享同一前向、损失与 `GradientTape`，因此
    对照重点是“谁负责更新变量”，而不是改变模型或数据。
    """

    if method not in ("manual", "keras_optimizer"):
        raise ValueError("method 必须是 manual 或 keras_optimizer。")
    if epochs < 1:
        raise ValueError("epochs 必须至少为 1。")
    if batch_size < 1:
        raise ValueError("batch_size 必须至少为 1。")
    if not 0.0 < learning_rate <= 1.0:
        raise ValueError("learning_rate 必须位于 (0, 1]。")

    set_global_seed(seed, enable_op_determinism=True)
    with tf.device("/CPU:0"):
        # stateless 随机数只由传入 seed 决定，方便验证初始参数可复现。
        weight = tf.Variable(
            tf.random.stateless_uniform([1, 1], seed=[seed, 1], minval=-0.5, maxval=0.5),
            name=f"weight_{method}",
        )
        bias = tf.Variable(
            tf.random.stateless_uniform([1], seed=[seed, 2], minval=-0.5, maxval=0.5),
            name=f"bias_{method}",
        )
        initial_weight = float(weight.numpy()[0, 0])
        initial_bias = float(bias.numpy()[0])
        initial_loss = float(
            _mean_squared_error(split.train_features, split.train_labels, weight, bias).numpy()
        )
        optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate)
        trace: list[dict[str, float | int]] = []
        record_interval = max(1, epochs // 8)
        dataset = build_dataset(
            split.train_ids,
            split.train_features,
            split.train_labels,
            batch_size=batch_size,
            seed=seed,
            shuffle=True,
        )

        for epoch in range(epochs):
            for _, features, labels in dataset:
                with tf.GradientTape() as tape:
                    loss = _mean_squared_error(features, labels, weight, bias)
                gradients = tape.gradient(loss, [weight, bias])
                if any(gradient is None for gradient in gradients):
                    raise RuntimeError("线性回归出现 None 梯度。")
                if not all(bool(tf.reduce_all(tf.math.is_finite(g)).numpy()) for g in gradients):
                    raise FloatingPointError("线性回归出现非有限梯度。")
                if method == "manual":
                    weight.assign_sub(learning_rate * gradients[0])
                    bias.assign_sub(learning_rate * gradients[1])
                else:
                    optimizer.apply_gradients(zip(gradients, [weight, bias]))

            if epoch == 0 or (epoch + 1) % record_interval == 0 or epoch == epochs - 1:
                epoch_loss = _mean_squared_error(
                    split.train_features, split.train_labels, weight, bias
                )
                trace.append({"epoch": epoch + 1, "train_loss": float(epoch_loss.numpy())})

        final_train_loss = float(
            _mean_squared_error(split.train_features, split.train_labels, weight, bias).numpy()
        )
        test_loss = float(
            _mean_squared_error(split.test_features, split.test_labels, weight, bias).numpy()
        )

    return {
        "method": method,
        "target_function": "y=3*x+2",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "train_sample_count": int(len(split.train_ids)),
        "test_sample_count": int(len(split.test_ids)),
        "initial_weight": initial_weight,
        "initial_bias": initial_bias,
        "initial_train_loss": initial_loss,
        "final_train_loss": final_train_loss,
        "test_loss": test_loss,
        "learned_weight": float(weight.numpy()[0, 0]),
        "learned_bias": float(bias.numpy()[0]),
        "loss_decreased": final_train_loss < initial_loss * 1e-3,
        "loss_trace": trace,
    }


def parameter_results_close(left: dict[str, Any], right: dict[str, Any], atol: float = 1e-6) -> bool:
    """检查两种更新路径是否在数值容差内得到相同参数。"""

    return bool(
        np.isclose(left["learned_weight"], right["learned_weight"], atol=atol)
        and np.isclose(left["learned_bias"], right["learned_bias"], atol=atol)
    )

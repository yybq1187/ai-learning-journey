"""用可手算的小例子理解 TensorFlow 自动微分和参数更新。"""

from __future__ import annotations

from typing import Any

import numpy as np
import tensorflow as tf

from tiny_tf_gpt.reproducibility import set_global_seed


def analytic_quadratic_gradients(w: float, b: float, x: float) -> tuple[float, float]:
    """计算 y=(w*x+b)^2 对 w 和 b 的解析梯度。

    设 z=w*x+b，则 y=z^2。链式法则给出：

    dy/dw = 2*z*x
    dy/db = 2*z
    """

    z = w * x + b
    return 2.0 * z * x, 2.0 * z


def autodiff_quadratic_gradients(w: float, b: float, x: float) -> tuple[float, float]:
    """用 `tf.GradientTape` 计算同一函数的梯度。"""

    w_variable = tf.Variable(float(w), dtype=tf.float32)
    b_variable = tf.Variable(float(b), dtype=tf.float32)
    x_tensor = tf.constant(float(x), dtype=tf.float32)

    with tf.GradientTape() as tape:
        output = (w_variable * x_tensor + b_variable) ** 2
    grad_w, grad_b = tape.gradient(output, [w_variable, b_variable])
    if grad_w is None or grad_b is None:
        raise RuntimeError("自动微分没有返回完整梯度。")
    return float(grad_w.numpy()), float(grad_b.numpy())


def compare_quadratic_gradients(
    w: float, b: float, x: float, tolerance: float = 1e-6
) -> dict[str, Any]:
    """比较解析梯度与自动微分结果。"""

    analytic = analytic_quadratic_gradients(w, b, x)
    autodiff = autodiff_quadratic_gradients(w, b, x)
    differences = [abs(left - right) for left, right in zip(analytic, autodiff)]
    return {
        "function": "y=(w*x+b)^2",
        "inputs": {"w": w, "b": b, "x": x},
        "analytic": {"dy_dw": analytic[0], "dy_db": analytic[1]},
        "autodiff": {"dy_dw": autodiff[0], "dy_db": autodiff[1]},
        "absolute_differences": {"dy_dw": differences[0], "dy_db": differences[1]},
        "tolerance": tolerance,
        "passed": all(value <= tolerance for value in differences),
    }


def train_tiny_linear_regression(
    steps: int = 160,
    learning_rate: float = 0.05,
    seed: int = 20260824,
) -> dict[str, Any]:
    """在 y=3x+2 的无噪声小数据上验证完整训练闭环。

    这个例子只用于确认数据、前向、损失、梯度和优化器更新能够工作，
    不是语言模型实验，也不用于证明泛化能力。
    """

    if steps < 1:
        raise ValueError("steps 必须至少为 1。")
    if not 0.0 < learning_rate <= 1.0:
        raise ValueError("learning_rate 必须位于 (0, 1]。")

    set_global_seed(seed, enable_op_determinism=True)
    x_values = tf.constant(np.linspace(-1.0, 1.0, 41), dtype=tf.float32)
    y_values = 3.0 * x_values + 2.0

    weight = tf.Variable(0.0, dtype=tf.float32, name="weight")
    bias = tf.Variable(0.0, dtype=tf.float32, name="bias")
    optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate)

    def calculate_loss() -> tf.Tensor:
        predictions = weight * x_values + bias
        return tf.reduce_mean((predictions - y_values) ** 2)

    initial_loss = float(calculate_loss().numpy())
    recorded_losses: list[dict[str, float | int]] = []
    record_interval = max(1, steps // 8)

    for step in range(steps):
        with tf.GradientTape() as tape:
            loss = calculate_loss()
        gradients = tape.gradient(loss, [weight, bias])
        if any(gradient is None for gradient in gradients):
            raise RuntimeError("线性回归训练出现 None 梯度。")
        if not all(bool(tf.reduce_all(tf.math.is_finite(gradient)).numpy()) for gradient in gradients):
            raise FloatingPointError("线性回归训练出现非有限梯度。")
        optimizer.apply_gradients(zip(gradients, [weight, bias]))
        if step == 0 or (step + 1) % record_interval == 0 or step == steps - 1:
            recorded_losses.append({"step": step + 1, "loss": float(loss.numpy())})

    final_loss = float(calculate_loss().numpy())
    return {
        "target_function": "y=3*x+2",
        "sample_count": int(x_values.shape[0]),
        "steps": steps,
        "learning_rate": learning_rate,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_decreased": final_loss < initial_loss * 1e-3,
        "learned_weight": float(weight.numpy()),
        "learned_bias": float(bias.numpy()),
        "loss_trace": recorded_losses,
    }

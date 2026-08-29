"""用同一函数对比 eager execution 与 `@tf.function` 图执行。"""

from __future__ import annotations

from typing import Any

import tensorflow as tf


def eager_polynomial(values: tf.Tensor) -> tf.Tensor:
    """Eager 模式下逐行执行 Python 调用，但数学表达式仍是 TensorFlow 算子。"""

    return values**2 + 2.0 * values + 1.0


@tf.function(
    input_signature=[tf.TensorSpec(shape=[None], dtype=tf.float32)],
    autograph=False,
)
def graph_polynomial(values: tf.Tensor) -> tf.Tensor:
    """把相同表达式追踪成可复用的 TensorFlow 图。"""

    return values**2 + 2.0 * values + 1.0


def _value_and_gradient(graph: bool) -> tuple[tf.Tensor, tf.Tensor]:
    values = tf.Variable([-2.0, 0.0, 3.0], dtype=tf.float32)
    with tf.GradientTape() as tape:
        output = graph_polynomial(values) if graph else eager_polynomial(values)
        total = tf.reduce_sum(output)
    gradient = tape.gradient(total, values)
    if gradient is None:
        raise RuntimeError("执行模式对照没有得到梯度。")
    return output, gradient


def execution_modes_report() -> dict[str, Any]:
    """报告两种执行方式的结果、梯度和可接受差异边界。"""

    eager_output, eager_gradient = _value_and_gradient(graph=False)
    graph_output, graph_gradient = _value_and_gradient(graph=True)
    concrete = graph_polynomial.get_concrete_function()
    outputs_equal = bool(tf.reduce_all(tf.equal(eager_output, graph_output)).numpy())
    gradients_equal = bool(tf.reduce_all(tf.equal(eager_gradient, graph_gradient)).numpy())
    return {
        "input": [-2.0, 0.0, 3.0],
        "eager_output": eager_output.numpy().tolist(),
        "graph_output": graph_output.numpy().tolist(),
        "eager_gradient": eager_gradient.numpy().tolist(),
        "graph_gradient": graph_gradient.numpy().tolist(),
        "outputs_equal": outputs_equal,
        "gradients_equal": gradients_equal,
        "graph_input_signature": concrete.inputs[0].shape.as_list(),
        "observation": (
            "两种模式在这个纯 TensorFlow 示例中数值一致；@tf.function 会先追踪计算图，"
            "适合重复执行，但 Python 副作用和动态控制流需要额外小心。"
        ),
    }

"""用小张量展示形状、广播、矩阵乘法和索引操作。"""

from __future__ import annotations

from typing import Any, Sequence

import tensorflow as tf


def _shape_list(tensor: tf.Tensor) -> list[int | None]:
    """把 TensorShape 转成便于写入 JSON 的列表。"""

    return tensor.shape.as_list()


def broadcast_add(left: tf.Tensor, right: tf.Tensor) -> tf.Tensor:
    """先解释性校验静态形状，再执行广播加法。

    TensorFlow 本身也会在运行时拒绝非法广播。这里提前调用
    `broadcast_static_shape`，是为了让学习示例得到更直接的中文错误边界。
    """

    try:
        tf.broadcast_static_shape(left.shape, right.shape)
    except ValueError as exc:
        raise ValueError(f"形状 {left.shape} 与 {right.shape} 不能广播。") from exc
    return left + right


def matrix_multiply(left: tf.Tensor, right: tf.Tensor) -> tf.Tensor:
    """执行二维矩阵乘法，并显式检查内侧维度。"""

    if left.shape.rank != 2 or right.shape.rank != 2:
        raise ValueError("matrix_multiply 只接受二维矩阵。")
    if left.shape[1] != right.shape[0]:
        raise ValueError(
            f"矩阵乘法要求左矩阵列数等于右矩阵行数，当前为 {left.shape} 和 {right.shape}。"
        )
    return tf.matmul(left, right)


@tf.function(
    input_signature=[tf.TensorSpec(shape=[None, 3], dtype=tf.float32)],
    autograph=False,
)
def dynamic_batch_row_sum(values: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """演示批大小未知时，静态形状和运行时动态形状可以同时存在。"""

    return tf.reduce_sum(values, axis=1), tf.shape(values)


def tensor_operations_report() -> dict[str, Any]:
    """生成阶段 B Notebook 和报告共用的确定性张量示例。"""

    scalar = tf.constant(3.0, dtype=tf.float32)
    vector = tf.constant([1.0, 2.0, 3.0], dtype=tf.float32)
    matrix = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=tf.float32)
    batch = tf.reshape(tf.range(24, dtype=tf.float32), [2, 3, 4])

    # [2, 3] + [3] 合法：右侧向量会被视为每一行共享的偏置。
    broadcast_result = broadcast_add(matrix, vector)
    right_matrix = tf.constant([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], tf.float32)
    matmul_result = matrix_multiply(matrix, right_matrix)
    reshaped = tf.reshape(matrix, [3, 2])
    transposed = tf.transpose(matrix)
    gathered = tf.gather(vector, [2, 0])

    row_sums_two, dynamic_shape_two = dynamic_batch_row_sum(matrix)
    row_sums_four, dynamic_shape_four = dynamic_batch_row_sum(
        tf.reshape(tf.range(12, dtype=tf.float32), [4, 3])
    )
    concrete = dynamic_batch_row_sum.get_concrete_function()

    return {
        "scalar": {"rank": scalar.shape.rank, "shape": _shape_list(scalar), "value": float(scalar)},
        "vector": {"rank": vector.shape.rank, "shape": _shape_list(vector), "values": vector.numpy().tolist()},
        "matrix": {"rank": matrix.shape.rank, "shape": _shape_list(matrix), "values": matrix.numpy().tolist()},
        "batch": {"rank": batch.shape.rank, "shape": _shape_list(batch)},
        "broadcast": {
            "left_shape": _shape_list(matrix),
            "right_shape": _shape_list(vector),
            "result_shape": _shape_list(broadcast_result),
            "values": broadcast_result.numpy().tolist(),
            "why_valid": "从末尾维度比较时 3 与 3 相等，缺失的批维度按 1 扩展。",
        },
        "matmul": {
            "left_shape": _shape_list(matrix),
            "right_shape": _shape_list(right_matrix),
            "result_shape": _shape_list(matmul_result),
            "values": matmul_result.numpy().tolist(),
        },
        "reshape": {"shape": _shape_list(reshaped), "values": reshaped.numpy().tolist()},
        "transpose": {"shape": _shape_list(transposed), "values": transposed.numpy().tolist()},
        "gather": {"indices": [2, 0], "shape": _shape_list(gathered), "values": gathered.numpy().tolist()},
        "dynamic_shape": {
            "signature_static_shape": concrete.inputs[0].shape.as_list(),
            "batch_two_runtime_shape": dynamic_shape_two.numpy().tolist(),
            "batch_four_runtime_shape": dynamic_shape_four.numpy().tolist(),
            "batch_two_row_sums": row_sums_two.numpy().tolist(),
            "batch_four_row_sums": row_sums_four.numpy().tolist(),
        },
    }


def explain_broadcast_shapes(left: Sequence[int], right: Sequence[int]) -> list[int]:
    """返回广播后的形状；用于练习和非法形状测试。"""

    try:
        output = tf.broadcast_static_shape(tf.TensorShape(left), tf.TensorShape(right))
    except ValueError as exc:
        raise ValueError(f"形状 {list(left)} 与 {list(right)} 不能广播。") from exc
    return [int(value) for value in output.as_list()]

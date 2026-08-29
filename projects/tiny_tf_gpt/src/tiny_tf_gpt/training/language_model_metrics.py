"""语言模型 token 级损失、准确率与困惑度。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import tensorflow as tf


@dataclass(frozen=True)
class LanguageModelMetrics:
    """一个完整数据集上的加权 token 指标。"""

    loss: float
    perplexity: float
    token_accuracy: float
    token_count: int


def token_loss_values(targets: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    """返回每个位置的 sparse cross-entropy，不提前执行 softmax。"""

    targets = tf.convert_to_tensor(targets)
    logits = tf.convert_to_tensor(logits)
    if not targets.dtype.is_integer:
        raise TypeError("targets 必须是整数 token ID。")
    tf.debugging.assert_equal(
        tf.shape(targets), tf.shape(logits)[:-1], message="targets 与 logits 前置形状不匹配。"
    )
    return tf.keras.losses.sparse_categorical_crossentropy(targets, logits, from_logits=True)


def perplexity_from_loss(loss: float) -> float:
    """把有限交叉熵转换为困惑度。"""

    if not math.isfinite(loss):
        raise ValueError("loss 必须是有限数值。")
    value = math.exp(loss)
    if not math.isfinite(value):
        raise ValueError("perplexity 溢出为非有限数值。")
    return value


def metrics_from_totals(
    *, loss_sum: float, correct_count: int, token_count: int
) -> LanguageModelMetrics:
    """按 token 数加权汇总多个大小不同的 batch。"""

    if token_count <= 0:
        raise ValueError("token_count 必须为正。")
    loss = float(loss_sum) / token_count
    accuracy = int(correct_count) / token_count
    if not np.isfinite(loss) or not 0.0 <= accuracy <= 1.0:
        raise ValueError("汇总指标包含非法数值。")
    return LanguageModelMetrics(
        loss=loss,
        perplexity=perplexity_from_loss(loss),
        token_accuracy=accuracy,
        token_count=int(token_count),
    )

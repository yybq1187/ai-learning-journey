"""仅使用训练序列统计带 Laplace 平滑的字符转移概率。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from tiny_tf_gpt.training.language_model_metrics import LanguageModelMetrics, metrics_from_totals


@dataclass(frozen=True)
class CountBigram:
    """训练集转移计数与对数概率。"""

    counts: np.ndarray
    log_probabilities: np.ndarray
    alpha: float


def fit_count_bigram(
    token_ids: Sequence[int], *, vocabulary_size: int, alpha: float = 1.0
) -> CountBigram:
    """只从给定训练 token 的相邻对建立计数基线。"""

    if vocabulary_size < 2:
        raise ValueError("vocabulary_size 必须至少为 2。")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha 必须是有限正数。")
    values = np.asarray(token_ids, dtype=np.int64)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("token_ids 必须是一维且至少包含两个 token。")
    if values.min() < 0 or values.max() >= vocabulary_size:
        raise ValueError("token ID 超出词表范围。")
    counts = np.zeros((vocabulary_size, vocabulary_size), dtype=np.int64)
    np.add.at(counts, (values[:-1], values[1:]), 1)
    smoothed = counts.astype(np.float64) + float(alpha)
    probabilities = smoothed / smoothed.sum(axis=1, keepdims=True)
    return CountBigram(counts=counts, log_probabilities=np.log(probabilities), alpha=float(alpha))


def gather_count_logits(model: CountBigram, input_ids: np.ndarray) -> np.ndarray:
    """按输入字符查询计数模型的 log probability，作为可比较的 logits。"""

    values = np.asarray(input_ids, dtype=np.int64)
    if values.size and (values.min() < 0 or values.max() >= len(model.counts)):
        raise ValueError("input_ids 超出计数模型范围。")
    return model.log_probabilities[values]


def evaluate_count_bigram(
    model: CountBigram, inputs: np.ndarray, targets: np.ndarray
) -> LanguageModelMetrics:
    """在固定窗口上评估计数模型，不更新任何转移计数。"""

    x = np.asarray(inputs, dtype=np.int64)
    y = np.asarray(targets, dtype=np.int64)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("inputs 和 targets 必须是形状相同的二维数组。")
    logits = gather_count_logits(model, x)
    selected = np.take_along_axis(logits, y[..., None], axis=-1)[..., 0]
    predictions = np.argmax(logits, axis=-1)
    return metrics_from_totals(
        loss_sum=float(-selected.sum()),
        correct_count=int((predictions == y).sum()),
        token_count=int(y.size),
    )

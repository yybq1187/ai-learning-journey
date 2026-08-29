"""将每个文本切分独立转换为下一字符预测窗口。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import tensorflow as tf


@dataclass(frozen=True)
class WindowedArrays:
    """固定长度输入和右移一位标签。"""

    inputs: np.ndarray
    targets: np.ndarray
    start_offsets: np.ndarray


def window_count(token_count: int, *, context_length: int, stride: int) -> int:
    """计算长度为 context_length+1 的窗口数量。"""

    if token_count < 0:
        raise ValueError("token_count 不能为负。")
    if context_length < 1 or stride < 1:
        raise ValueError("context_length 和 stride 必须为正整数。")
    required = context_length + 1
    if token_count < required:
        return 0
    return 1 + (token_count - required) // stride


def build_language_model_windows(
    token_ids: Sequence[int], *, context_length: int, stride: int
) -> WindowedArrays:
    """建立 `x=t[i:i+L]`、`y=t[i+1:i+L+1]` 的监督样本。"""

    if context_length < 1 or stride < 1:
        raise ValueError("context_length 和 stride 必须为正整数。")
    values = np.asarray(token_ids, dtype=np.int32)
    if values.ndim != 1:
        raise ValueError("token_ids 必须是一维序列。")
    count = window_count(len(values), context_length=context_length, stride=stride)
    if count == 0:
        raise ValueError("当前切分太短，无法构造一个完整语言模型窗口。")
    starts = np.arange(count, dtype=np.int64) * stride
    full = np.stack([values[start : start + context_length + 1] for start in starts])
    return WindowedArrays(
        inputs=np.ascontiguousarray(full[:, :-1]),
        targets=np.ascontiguousarray(full[:, 1:]),
        start_offsets=starts,
    )


def make_language_model_dataset(
    windows: WindowedArrays,
    *,
    batch_size: int,
    seed: int,
    shuffle: bool,
    shuffle_buffer_size: int,
    drop_remainder: bool,
    reshuffle_each_iteration: bool,
) -> tf.data.Dataset:
    """构建确定性的 `shuffle → batch → prefetch` 字符语言模型流水线。"""

    if batch_size < 1 or shuffle_buffer_size < 1:
        raise ValueError("batch_size 和 shuffle_buffer_size 必须为正整数。")
    if windows.inputs.shape != windows.targets.shape or windows.inputs.ndim != 2:
        raise ValueError("inputs 和 targets 必须是形状相同的二维数组。")
    if len(windows.inputs) == 0:
        raise ValueError("空窗口不能构造 Dataset。")
    dataset = tf.data.Dataset.from_tensor_slices((windows.inputs, windows.targets))
    if shuffle:
        dataset = dataset.shuffle(
            min(len(windows.inputs), shuffle_buffer_size),
            seed=seed,
            reshuffle_each_iteration=reshuffle_each_iteration,
        )
    dataset = dataset.batch(batch_size, drop_remainder=drop_remainder)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    options = tf.data.Options()
    options.experimental_deterministic = True
    return dataset.with_options(options)


def assert_shifted_targets(inputs: np.ndarray, targets: np.ndarray) -> None:
    """检查同一窗口内 `target[:-1] == input[1:]`。"""

    if inputs.shape != targets.shape or inputs.ndim != 2:
        raise ValueError("inputs 和 targets 必须是形状相同的二维数组。")
    if inputs.shape[1] < 2:
        raise ValueError("窗口长度至少为 2 才能检查右移关系。")
    if not np.array_equal(inputs[:, 1:], targets[:, :-1]):
        raise ValueError("目标序列不是输入序列右移一位得到的。")

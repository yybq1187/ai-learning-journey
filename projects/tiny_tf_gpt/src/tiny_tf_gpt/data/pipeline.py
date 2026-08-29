"""构建确定性 `tf.data` 流水线，并显式保护训练/测试边界。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import tensorflow as tf


@dataclass(frozen=True)
class RegressionSplit:
    """线性回归的训练/测试数组；ID 用于审计集合边界。"""

    train_ids: np.ndarray
    train_features: np.ndarray
    train_labels: np.ndarray
    test_ids: np.ndarray
    test_features: np.ndarray
    test_labels: np.ndarray


def make_regression_split(sample_count: int = 50, test_stride: int = 5) -> RegressionSplit:
    """生成 `y=3x+2` 数据，并按稳定 ID 划分训练集和测试集。

    测试样本使用固定步长选取，而不是在构建 Dataset 后随机切走。这使集合
    归属先于 shuffle 和 batch 确定，从流程上避免测试样本混进训练迭代器。
    """

    if not isinstance(sample_count, int) or isinstance(sample_count, bool) or sample_count < 10:
        raise ValueError("sample_count 必须是至少为 10 的整数。")
    if not isinstance(test_stride, int) or isinstance(test_stride, bool):
        raise TypeError("test_stride 必须是整数。")
    if not 2 <= test_stride < sample_count:
        raise ValueError("test_stride 必须大于等于 2 且小于 sample_count。")

    ids = np.arange(sample_count, dtype=np.int64)
    features = np.linspace(-1.0, 1.0, sample_count, dtype=np.float32).reshape(-1, 1)
    labels = (3.0 * features + 2.0).astype(np.float32)
    test_mask = ids % test_stride == 0
    split = RegressionSplit(
        train_ids=ids[~test_mask],
        train_features=features[~test_mask],
        train_labels=labels[~test_mask],
        test_ids=ids[test_mask],
        test_features=features[test_mask],
        test_labels=labels[test_mask],
    )
    assert_disjoint_ids(split.train_ids, split.test_ids)
    return split


def assert_disjoint_ids(train_ids: Iterable[int], test_ids: Iterable[int]) -> None:
    """拒绝训练 ID 与测试 ID 重叠，避免无意的数据泄漏。"""

    overlap = sorted(set(int(value) for value in train_ids) & set(int(value) for value in test_ids))
    if overlap:
        raise ValueError(f"训练集与测试集存在重叠 ID: {overlap}")


def build_dataset(
    ids: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    *,
    batch_size: int,
    seed: int,
    shuffle: bool,
    feature_scale: float = 1.0,
    drop_remainder: bool = False,
) -> tf.data.Dataset:
    """构建 `shuffle -> map -> batch -> prefetch` 的确定性流水线。"""

    ids = np.asarray(ids)
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)
    if ids.ndim != 1:
        raise ValueError("ids 必须是一维数组。")
    if features.ndim != 2 or labels.ndim != 2:
        raise ValueError("features 和 labels 必须是二维数组 [样本, 特征]。")
    if not len(ids):
        raise ValueError("空数据不能构建训练流水线。")
    if not (len(ids) == len(features) == len(labels)):
        raise ValueError("ids、features 和 labels 的样本数必须相同。")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size 必须是正整数。")
    if not np.isfinite(feature_scale) or feature_scale == 0.0:
        raise ValueError("feature_scale 必须是有限非零数。")

    dataset = tf.data.Dataset.from_tensor_slices((ids, features, labels))
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(ids),
            seed=seed,
            reshuffle_each_iteration=False,
        )

    # map 在 batch 前运行，因此函数处理的是单个样本；它展示了特征变换如何
    # 进入输入管线。训练回归时 feature_scale 使用 1，避免改变目标函数含义。
    @tf.autograph.experimental.do_not_convert
    def scale_sample(
        item_id: tf.Tensor, x: tf.Tensor, y: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """这个映射只由 TensorFlow 算子组成，无需把 Python 源码转换为图。"""

        return item_id, x * tf.cast(feature_scale, x.dtype), y

    dataset = dataset.map(
        scale_sample,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    dataset = dataset.batch(batch_size, drop_remainder=drop_remainder)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    options = tf.data.Options()
    options.experimental_deterministic = True
    return dataset.with_options(options)


def collect_batch_ids(dataset: tf.data.Dataset) -> list[list[int]]:
    """读取每个 batch 的稳定 ID，便于检查顺序和最后一个小 batch。"""

    batches: list[list[int]] = []
    for ids, _, _ in dataset:
        batches.append([int(value) for value in ids.numpy().tolist()])
    return batches

"""按连续字符区间建立训练、验证和测试集合。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class TextPartition:
    """一个连续区间；start 包含、end_exclusive 不包含。"""

    name: str
    start: int
    end_exclusive: int
    text: str
    sha256: str


def _partition(name: str, start: int, end: int, text: str) -> TextPartition:
    content = text[start:end]
    return TextPartition(
        name=name,
        start=start,
        end_exclusive=end,
        text=content,
        sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )


def continuous_split(
    text: str,
    *,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
) -> dict[str, TextPartition]:
    """先冻结连续边界，再进行词表构造和窗口化。

    连续切分使窗口无法跨集合边界；它不随机打散文本，因此保留字符序列顺序。
    """

    if len(text) < 3:
        raise ValueError("文本至少需要 3 个字符才能切成三个非空集合。")
    if abs(train_fraction + validation_fraction + test_fraction - 1.0) > 1e-12:
        raise ValueError("切分比例之和必须为 1。")
    if min(train_fraction, validation_fraction, test_fraction) <= 0:
        raise ValueError("三个切分比例都必须大于 0。")
    train_end = int(len(text) * train_fraction)
    validation_end = train_end + int(len(text) * validation_fraction)
    if train_end <= 0 or validation_end <= train_end or validation_end >= len(text):
        raise ValueError("当前文本长度和比例不能产生三个非空集合。")
    return {
        "train": _partition("train", 0, train_end, text),
        "validation": _partition("validation", train_end, validation_end, text),
        "test": _partition("test", validation_end, len(text), text),
    }

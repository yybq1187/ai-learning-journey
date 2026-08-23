"""集中设置随机种子和确定性选项。"""

from __future__ import annotations

import os
import random

import numpy as np
import tensorflow as tf


def set_global_seed(seed: int, enable_op_determinism: bool = True) -> None:
    """设置 Python、NumPy 和 TensorFlow 随机种子。

    固定随机种子能够减少实验之间无关的波动，但不同硬件、不同
    TensorFlow 版本或部分 GPU 算子仍可能产生差异，因此报告中仍要记录环境。
    """

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed 必须是整数。")

    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    if enable_op_determinism:
        tf.config.experimental.enable_op_determinism()

"""读取并校验项目配置，避免脚本各自解释同一字段。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EnvironmentConfig:
    """环境检查和基础示例共用的最小配置。"""

    schema_version: str
    seed: int
    matrix_size: int
    linear_regression_steps: int
    linear_regression_learning_rate: float
    enable_op_determinism: bool


@dataclass(frozen=True)
class StageBConfig:
    """阶段 B 的张量、数据流水线和线性回归实验配置。"""

    schema_version: str
    seed: int
    sample_count: int
    test_stride: int
    batch_size: int
    epochs: int
    learning_rate: float
    feature_scale: float
    enable_op_determinism: bool


def _require_exact_keys(data: dict[str, Any], expected: set[str]) -> None:
    """拒绝缺失和未知字段，防止拼写错误被静默忽略。"""

    actual = set(data)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing or unknown:
        raise ValueError(f"配置字段不匹配: missing={missing}, unknown={unknown}")


def load_environment_config(path: Path) -> EnvironmentConfig:
    """从 JSON 文件加载经过边界检查的环境配置。"""

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("环境配置必须是 JSON 对象。")

    expected = {
        "schema_version",
        "seed",
        "matrix_size",
        "linear_regression_steps",
        "linear_regression_learning_rate",
        "enable_op_determinism",
    }
    _require_exact_keys(data, expected)

    if data["schema_version"] != "tiny_tf_gpt.environment.v1":
        raise ValueError("不支持的环境配置 schema_version。")
    if not isinstance(data["seed"], int) or isinstance(data["seed"], bool):
        raise TypeError("seed 必须是整数。")
    if not isinstance(data["matrix_size"], int) or not 8 <= data["matrix_size"] <= 2048:
        raise ValueError("matrix_size 必须是 8 到 2048 之间的整数。")
    if (
        not isinstance(data["linear_regression_steps"], int)
        or not 1 <= data["linear_regression_steps"] <= 10000
    ):
        raise ValueError("linear_regression_steps 必须是 1 到 10000 之间的整数。")
    learning_rate = data["linear_regression_learning_rate"]
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)):
        raise TypeError("linear_regression_learning_rate 必须是数值。")
    if not 0.0 < float(learning_rate) <= 1.0:
        raise ValueError("linear_regression_learning_rate 必须位于 (0, 1]。")
    if not isinstance(data["enable_op_determinism"], bool):
        raise TypeError("enable_op_determinism 必须是布尔值。")

    return EnvironmentConfig(
        schema_version=data["schema_version"],
        seed=data["seed"],
        matrix_size=data["matrix_size"],
        linear_regression_steps=data["linear_regression_steps"],
        linear_regression_learning_rate=float(learning_rate),
        enable_op_determinism=data["enable_op_determinism"],
    )


def load_stage_b_config(path: Path) -> StageBConfig:
    """读取阶段 B 配置，并在运行前拒绝容易被忽略的非法取值。"""

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("阶段 B 配置必须是 JSON 对象。")

    expected = {
        "schema_version",
        "seed",
        "sample_count",
        "test_stride",
        "batch_size",
        "epochs",
        "learning_rate",
        "feature_scale",
        "enable_op_determinism",
    }
    _require_exact_keys(data, expected)

    if data["schema_version"] != "tiny_tf_gpt.stage_b.v1":
        raise ValueError("不支持的阶段 B 配置 schema_version。")
    integer_fields = ("seed", "sample_count", "test_stride", "batch_size", "epochs")
    for field in integer_fields:
        if not isinstance(data[field], int) or isinstance(data[field], bool):
            raise TypeError(f"{field} 必须是整数。")
    if data["sample_count"] < 10:
        raise ValueError("sample_count 必须至少为 10。")
    if not 2 <= data["test_stride"] < data["sample_count"]:
        raise ValueError("test_stride 必须大于等于 2 且小于 sample_count。")
    if data["batch_size"] < 1:
        raise ValueError("batch_size 必须至少为 1。")
    if data["epochs"] < 1:
        raise ValueError("epochs 必须至少为 1。")

    for field in ("learning_rate", "feature_scale"):
        value = data[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{field} 必须是数值。")
    if not 0.0 < float(data["learning_rate"]) <= 1.0:
        raise ValueError("learning_rate 必须位于 (0, 1]。")
    if float(data["feature_scale"]) == 0.0:
        raise ValueError("feature_scale 不能为 0。")
    if not math.isfinite(float(data["feature_scale"])):
        raise ValueError("feature_scale 必须是有限数值。")
    if not isinstance(data["enable_op_determinism"], bool):
        raise TypeError("enable_op_determinism 必须是布尔值。")

    return StageBConfig(
        schema_version=data["schema_version"],
        seed=data["seed"],
        sample_count=data["sample_count"],
        test_stride=data["test_stride"],
        batch_size=data["batch_size"],
        epochs=data["epochs"],
        learning_rate=float(data["learning_rate"]),
        feature_scale=float(data["feature_scale"]),
        enable_op_determinism=data["enable_op_determinism"],
    )

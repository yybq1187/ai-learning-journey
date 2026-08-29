"""阶段 E 因果注意力配置加载与严格校验。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StageEConfig:
    """阶段 E 执行前冻结的全部参数。"""

    schema_version: str
    experiment_id: str
    seed: int
    d_model: int
    num_heads: int
    head_dim: int
    dropout_rate: float
    use_bias: bool
    mask_example_length: int
    demo_batch_size: int
    demo_sequence_length: int
    comparison_atol: float


_FIELDS = set(StageEConfig.__dataclass_fields__)


def load_stage_e_config(path: Path) -> StageEConfig:
    """加载阶段 E 配置，拒绝隐式默认值和未知字段。"""

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("阶段 E 配置必须是 JSON 对象。")
    missing = sorted(_FIELDS - set(data))
    unknown = sorted(set(data) - _FIELDS)
    if missing or unknown:
        raise ValueError(f"阶段 E 配置字段不匹配: missing={missing}, unknown={unknown}")
    if data["schema_version"] != "tiny_tf_gpt.stage_e.v1":
        raise ValueError("不支持的阶段 E schema_version。")
    if not isinstance(data["experiment_id"], str) or not data["experiment_id"]:
        raise TypeError("experiment_id 必须是非空字符串。")
    for name in (
        "seed",
        "d_model",
        "num_heads",
        "head_dim",
        "mask_example_length",
        "demo_batch_size",
        "demo_sequence_length",
    ):
        value = data[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} 必须是正整数。")
    if data["d_model"] % data["num_heads"] != 0:
        raise ValueError("d_model 必须能被 num_heads 整除。")
    if data["head_dim"] != data["d_model"] // data["num_heads"]:
        raise ValueError("head_dim 必须等于 d_model / num_heads。")
    if not isinstance(data["use_bias"], bool):
        raise TypeError("use_bias 必须是布尔值。")
    for name in ("dropout_rate", "comparison_atol"):
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} 必须是数值。")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} 必须是有限值。")
    if not 0.0 <= float(data["dropout_rate"]) < 1.0:
        raise ValueError("dropout_rate 必须位于 [0, 1)。")
    if float(data["comparison_atol"]) <= 0:
        raise ValueError("comparison_atol 必须为正。")
    data["dropout_rate"] = float(data["dropout_rate"])
    data["comparison_atol"] = float(data["comparison_atol"])
    return StageEConfig(**data)

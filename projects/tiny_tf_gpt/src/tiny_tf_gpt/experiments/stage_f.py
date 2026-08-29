"""阶段 F decoder-only GPT 配置与参数量公式。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StageFConfig:
    """阶段 F 执行前冻结的结构和验证参数。"""

    schema_version: str
    experiment_id: str
    seed: int
    vocabulary_size: int
    vocabulary_fingerprint: str
    context_length: int
    d_model: int
    num_heads: int
    head_dim: int
    num_layers: int
    d_ff: int
    embedding_dropout_rate: float
    attention_dropout_rate: float
    residual_dropout_rate: float
    layer_norm_epsilon: float
    attention_use_bias: bool
    ffn_use_bias: bool
    output_use_bias: bool
    tie_token_embeddings: bool
    activation: str
    demo_batch_size: int
    demo_sequence_length: int
    comparison_atol: float


_FIELDS = set(StageFConfig.__dataclass_fields__)
_INT_FIELDS = (
    "seed",
    "vocabulary_size",
    "context_length",
    "d_model",
    "num_heads",
    "head_dim",
    "num_layers",
    "d_ff",
    "demo_batch_size",
    "demo_sequence_length",
)
_FLOAT_FIELDS = (
    "embedding_dropout_rate",
    "attention_dropout_rate",
    "residual_dropout_rate",
    "layer_norm_epsilon",
    "comparison_atol",
)
_BOOL_FIELDS = (
    "attention_use_bias",
    "ffn_use_bias",
    "output_use_bias",
    "tie_token_embeddings",
)


def load_stage_f_config(path: Path) -> StageFConfig:
    """严格加载配置，不接受隐式默认值或未知字段。"""

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("阶段 F 配置必须是 JSON 对象。")
    missing = sorted(_FIELDS - set(data))
    unknown = sorted(set(data) - _FIELDS)
    if missing or unknown:
        raise ValueError(f"阶段 F 配置字段不匹配: missing={missing}, unknown={unknown}")
    if data["schema_version"] != "tiny_tf_gpt.stage_f.v1":
        raise ValueError("不支持的阶段 F schema_version。")
    if not isinstance(data["experiment_id"], str) or not data["experiment_id"]:
        raise TypeError("experiment_id 必须是非空字符串。")
    fingerprint = data["vocabulary_fingerprint"]
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        raise ValueError("vocabulary_fingerprint 必须是 64 位 SHA-256。")
    try:
        int(fingerprint, 16)
    except ValueError as exc:
        raise ValueError("vocabulary_fingerprint 必须是十六进制 SHA-256。") from exc

    for name in _INT_FIELDS:
        value = data[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} 必须是正整数。")
    for name in _BOOL_FIELDS:
        if not isinstance(data[name], bool):
            raise TypeError(f"{name} 必须是布尔值。")
    for name in _FLOAT_FIELDS:
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} 必须是数值。")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} 必须是有限值。")

    for name in (
        "embedding_dropout_rate",
        "attention_dropout_rate",
        "residual_dropout_rate",
    ):
        if not 0.0 <= float(data[name]) < 1.0:
            raise ValueError(f"{name} 必须位于 [0, 1)。")
    if float(data["layer_norm_epsilon"]) <= 0 or float(data["comparison_atol"]) <= 0:
        raise ValueError("layer_norm_epsilon 和 comparison_atol 必须为正。")
    if data["vocabulary_size"] < 2:
        raise ValueError("vocabulary_size 必须至少为 2。")
    if data["d_model"] % data["num_heads"] != 0:
        raise ValueError("d_model 必须能被 num_heads 整除。")
    if data["head_dim"] != data["d_model"] // data["num_heads"]:
        raise ValueError("head_dim 必须等于 d_model / num_heads。")
    if data["d_ff"] <= data["d_model"]:
        raise ValueError("d_ff 必须大于 d_model。")
    if data["demo_sequence_length"] > data["context_length"]:
        raise ValueError("demo_sequence_length 不能超过 context_length。")
    if data["activation"] != "gelu_exact":
        raise ValueError("阶段 F 只允许 gelu_exact。")
    if data["tie_token_embeddings"]:
        raise ValueError("阶段 F 冻结为不共享 token embedding 与输出投影。")

    for name in _FLOAT_FIELDS:
        data[name] = float(data[name])
    return StageFConfig(**data)


def expected_parameter_breakdown(config: StageFConfig) -> dict[str, int]:
    """按冻结结构计算每个组件的理论参数量。"""

    token_embedding = config.vocabulary_size * config.d_model
    position_embedding = config.context_length * config.d_model
    attention = 4 * config.d_model * config.d_model
    if config.attention_use_bias:
        attention += 4 * config.d_model
    layer_norms = 4 * config.d_model  # 两个 LN，各含 gamma 和 beta。
    feed_forward = 2 * config.d_model * config.d_ff
    if config.ffn_use_bias:
        feed_forward += config.d_ff + config.d_model
    one_block = attention + layer_norms + feed_forward
    final_layer_norm = 2 * config.d_model
    output_projection = config.d_model * config.vocabulary_size
    if config.output_use_bias:
        output_projection += config.vocabulary_size
    total = (
        token_embedding
        + position_embedding
        + config.num_layers * one_block
        + final_layer_norm
        + output_projection
    )
    return {
        "token_embedding": token_embedding,
        "position_embedding": position_embedding,
        "attention_per_block": attention,
        "layer_norms_per_block": layer_norms,
        "feed_forward_per_block": feed_forward,
        "one_block": one_block,
        "all_blocks": config.num_layers * one_block,
        "final_layer_norm": final_layer_norm,
        "output_projection": output_projection,
        "total": total,
    }

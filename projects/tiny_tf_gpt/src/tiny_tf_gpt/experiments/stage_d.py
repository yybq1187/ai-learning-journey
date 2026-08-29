"""阶段 D Bigram 实验配置与阶段 C 数据加载。"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tiny_tf_gpt.data.char_tokenizer import CharTokenizer
from tiny_tf_gpt.data.config import StageCDataConfig, load_stage_c_config
from tiny_tf_gpt.data.dataset import build_language_model_windows, make_language_model_dataset


@dataclass(frozen=True)
class StageDConfig:
    """阶段 D 正式训练前冻结的全部实验参数和阶段 C 指纹。"""

    schema_version: str
    experiment_id: str
    model_type: str
    seed: int
    vocabulary_size: int
    context_length: int
    batch_size: int
    optimizer: str
    learning_rate: float
    gradient_clip_norm: float
    max_epochs: int
    early_stopping_patience: int
    early_stopping_min_delta: float
    count_bigram_alpha: float
    smoke_steps: int
    generation_prompt: str
    generation_length: int
    generation_temperatures: tuple[float, ...]
    source_sha256: str
    clean_sha256: str
    vocabulary_fingerprint: str
    train_split_sha256: str
    validation_split_sha256: str
    test_split_sha256: str


@dataclass(frozen=True)
class PreparedStageDData:
    """正式实验需要的 token、窗口和 Dataset；正文不进入公开报告。"""

    tokenizer: CharTokenizer
    token_ids: dict[str, tuple[int, ...]]
    windows: dict[str, Any]
    datasets: dict[str, Any]


_FIELDS = set(StageDConfig.__dataclass_fields__)
_HASH_FIELDS = (
    "source_sha256",
    "clean_sha256",
    "vocabulary_fingerprint",
    "train_split_sha256",
    "validation_split_sha256",
    "test_split_sha256",
)


def load_stage_d_config(path: Path) -> StageDConfig:
    """严格加载配置，拒绝任何未知或缺失字段。"""

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("阶段 D 配置必须是 JSON 对象。")
    missing = sorted(_FIELDS - set(data))
    unknown = sorted(set(data) - _FIELDS)
    if missing or unknown:
        raise ValueError(f"阶段 D 配置字段不匹配: missing={missing}, unknown={unknown}")
    if data["schema_version"] != "tiny_tf_gpt.stage_d.v1":
        raise ValueError("不支持的阶段 D schema_version。")
    if data["model_type"] != "character_bigram" or data["optimizer"] != "adam":
        raise ValueError("阶段 D 只允许 character_bigram + adam。")
    for name in (
        "seed",
        "vocabulary_size",
        "context_length",
        "batch_size",
        "max_epochs",
        "early_stopping_patience",
        "smoke_steps",
        "generation_length",
    ):
        if not isinstance(data[name], int) or isinstance(data[name], bool) or data[name] < 1:
            raise ValueError(f"{name} 必须是正整数。")
    for name in (
        "learning_rate",
        "gradient_clip_norm",
        "early_stopping_min_delta",
        "count_bigram_alpha",
    ):
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} 必须是数值。")
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{name} 必须是有限正数。")
    temperatures = data["generation_temperatures"]
    if not isinstance(temperatures, list) or not temperatures:
        raise TypeError("generation_temperatures 必须是非空数组。")
    normalized_temperatures: list[float] = []
    for value in temperatures:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("每个 temperature 都必须是数值。")
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError("temperature 必须是有限非负数。")
        normalized_temperatures.append(number)
    if len(set(normalized_temperatures)) != len(normalized_temperatures):
        raise ValueError("generation_temperatures 不能重复。")
    for name in ("experiment_id", "generation_prompt"):
        if not isinstance(data[name], str) or not data[name]:
            raise TypeError(f"{name} 必须是非空字符串。")
    for name in _HASH_FIELDS:
        value = data[name]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"{name} 必须是小写 SHA-256。")
    data["generation_temperatures"] = tuple(normalized_temperatures)
    return StageDConfig(**data)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_stage_c_contract(
    stage_d: StageDConfig, stage_c: StageCDataConfig, report: dict[str, Any], tokenizer: CharTokenizer
) -> None:
    """确保阶段 D 没有悄悄替换阶段 C 的数据、词表或窗口配置。"""

    checks = {
        "source_sha256": report["source"]["raw_sha256"] == stage_d.source_sha256,
        "clean_sha256": report["cleaning"]["clean_sha256"] == stage_d.clean_sha256,
        "vocabulary_fingerprint": (
            tokenizer.to_public_dict()["fingerprint_sha256"] == stage_d.vocabulary_fingerprint
        ),
        "vocabulary_size": tokenizer.vocabulary_size == stage_d.vocabulary_size,
        "context_length": stage_c.context_length == stage_d.context_length,
        "batch_size": stage_c.batch_size == stage_d.batch_size,
    }
    split_hashes = {
        row["name"]: row["sha256"] for row in report["split"]["partitions"]
    }
    checks.update(
        {
            "train_split_sha256": split_hashes["train"] == stage_d.train_split_sha256,
            "validation_split_sha256": (
                split_hashes["validation"] == stage_d.validation_split_sha256
            ),
            "test_split_sha256": split_hashes["test"] == stage_d.test_split_sha256,
        }
    )
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise ValueError(f"阶段 C 冻结契约不匹配: {failed}")


def load_prepared_stage_d_data(project_root: Path, config: StageDConfig) -> PreparedStageDData:
    """读取忽略目录中的切分正文，重新编码并建立 train/val/test Dataset。"""

    stage_c = load_stage_c_config(project_root / "configs" / "stage_c_char_data.json")
    report = json.loads(
        (project_root / "reports" / "stage_c_data_report.json").read_text(encoding="utf-8")
    )
    tokenizer = CharTokenizer.load(project_root / "data" / "manifests" / "char_vocabulary.json")
    verify_stage_c_contract(config, stage_c, report, tokenizer)

    expected_hashes = {
        "train": config.train_split_sha256,
        "validation": config.validation_split_sha256,
        "test": config.test_split_sha256,
    }
    token_ids: dict[str, tuple[int, ...]] = {}
    windows: dict[str, Any] = {}
    datasets: dict[str, Any] = {}
    for name in ("train", "validation", "test"):
        path = project_root / "data" / "processed" / f"{name}.txt"
        if not path.exists():
            raise FileNotFoundError("阶段 C 处理文本缺失，请先运行 prepare_char_data.py。")
        text = path.read_text(encoding="utf-8")
        if _sha256_text(text) != expected_hashes[name]:
            raise ValueError(f"{name} 处理文本哈希不匹配。")
        encoded = tokenizer.encode(text)
        if encoded.unknown_count:
            raise ValueError(f"{name} 出现冻结报告之外的未知字符。")
        token_ids[name] = encoded.token_ids
        windows[name] = build_language_model_windows(
            encoded.token_ids,
            context_length=config.context_length,
            stride=stage_c.window_stride,
        )
        datasets[name] = make_language_model_dataset(
            windows[name],
            batch_size=config.batch_size,
            seed=config.seed,
            shuffle=name == "train",
            shuffle_buffer_size=stage_c.shuffle_buffer_size,
            drop_remainder=stage_c.drop_remainder,
            reshuffle_each_iteration=stage_c.reshuffle_each_iteration,
        )
    return PreparedStageDData(
        tokenizer=tokenizer,
        token_ids=token_ids,
        windows=windows,
        datasets=datasets,
    )

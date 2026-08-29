"""阶段 C 文本数据配置。

我把下载来源、哈希、切分比例和窗口参数放在同一个严格配置中。脚本遇到
拼写错误、未知字段或不合理取值时会立即失败，避免不同入口悄悄采用不同参数。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


@dataclass(frozen=True)
class StageCDataConfig:
    """阶段 C 下载、切分、字符编码和窗口构造的冻结参数。"""

    schema_version: str
    source_id: str
    title: str
    author: str
    language: str
    source_page: str
    download_url: str
    license_page: str
    snapshot_verified_on: str
    expected_sha256: str
    encoding: str
    raw_filename: str
    max_download_bytes: int
    train_fraction: float
    validation_fraction: float
    test_fraction: float
    context_length: int
    window_stride: int
    batch_size: int
    shuffle_buffer_size: int
    seed: int
    unknown_token: str
    unknown_token_id: int
    drop_remainder: bool
    reshuffle_each_iteration: bool


_FIELDS = set(StageCDataConfig.__dataclass_fields__)


def _exact_keys(data: dict[str, Any]) -> None:
    missing = sorted(_FIELDS - set(data))
    unknown = sorted(set(data) - _FIELDS)
    if missing or unknown:
        raise ValueError(f"阶段 C 配置字段不匹配: missing={missing}, unknown={unknown}")


def _plain_int(data: dict[str, Any], name: str, minimum: int) -> int:
    value = data[name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} 必须是整数。")
    if value < minimum:
        raise ValueError(f"{name} 必须大于等于 {minimum}。")
    return value


def load_stage_c_config(path: Path) -> StageCDataConfig:
    """读取并完整校验阶段 C JSON 配置。"""

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("阶段 C 配置必须是 JSON 对象。")
    _exact_keys(data)
    if data["schema_version"] != "tiny_tf_gpt.stage_c.v1":
        raise ValueError("不支持的阶段 C schema_version。")

    for name in (
        "source_id",
        "title",
        "author",
        "language",
        "source_page",
        "download_url",
        "license_page",
        "snapshot_verified_on",
        "expected_sha256",
        "encoding",
        "raw_filename",
        "unknown_token",
    ):
        if not isinstance(data[name], str) or not data[name].strip():
            raise TypeError(f"{name} 必须是非空字符串。")

    for name in ("source_page", "download_url", "license_page"):
        parsed = urlparse(data[name])
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"{name} 必须是完整 HTTPS URL。")
    if Path(data["raw_filename"]).name != data["raw_filename"]:
        raise ValueError("raw_filename 只能是文件名，不能包含目录。")
    if data["encoding"].lower() != "utf-8":
        raise ValueError("阶段 C 固定使用 UTF-8。")
    if not re.fullmatch(r"[0-9a-f]{64}", data["expected_sha256"]):
        raise ValueError("expected_sha256 必须是 64 位小写十六进制字符串。")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", data["snapshot_verified_on"]):
        raise ValueError("snapshot_verified_on 必须使用 YYYY-MM-DD。")

    integer_minimums = {
        "max_download_bytes": 1,
        "context_length": 2,
        "window_stride": 1,
        "batch_size": 1,
        "shuffle_buffer_size": 1,
        "seed": 0,
        "unknown_token_id": 0,
    }
    for name, minimum in integer_minimums.items():
        _plain_int(data, name, minimum)
    if data["window_stride"] > data["context_length"]:
        raise ValueError("window_stride 不能大于 context_length。")
    if data["unknown_token_id"] != 0:
        raise ValueError("阶段 C 约定 [UNK] 的 ID 固定为 0。")

    fractions: list[float] = []
    for name in ("train_fraction", "validation_fraction", "test_fraction"):
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} 必须是数值。")
        number = float(value)
        if not math.isfinite(number) or not 0.0 < number < 1.0:
            raise ValueError(f"{name} 必须是 (0, 1) 内的有限数值。")
        fractions.append(number)
    if not math.isclose(sum(fractions), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("训练、验证和测试比例之和必须为 1。")
    for name in ("drop_remainder", "reshuffle_each_iteration"):
        if not isinstance(data[name], bool):
            raise TypeError(f"{name} 必须是布尔值。")

    return StageCDataConfig(**data)

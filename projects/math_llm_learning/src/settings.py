"""读取真实调用配置，同时避免在检查输出中泄露凭据。

配置层只负责把 ``.env`` 或进程环境转换为经过校验的不可变对象。调用代码不再
直接读取环境变量，这样可以集中检查模式、超时和价格字段，也便于在测试中传入
一份独立的字典，而不污染当前进程环境。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal, Mapping, cast

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
API_MODES = {"responses", "chat_completions"}
SCHEMA_MODES = {"prompt", "native"}

ApiMode = Literal["responses", "chat_completions"]
SchemaMode = Literal["prompt", "native"]


@dataclass(frozen=True)
class LLMSettings:
    """保存一次实验使用的调用配置。

    ``public_summary`` 有意只暴露“是否配置”，不返回密钥、完整接口地址、密钥长度
    或前后缀。这个边界同时用于 dry-run、Streamlit 和后续公开报告。
    """

    api_key: str | None
    base_url: str | None
    model: str | None
    provider_label: str | None
    api_mode: ApiMode
    schema_mode: SchemaMode
    timeout_seconds: float
    input_price_per_million: Decimal | None
    output_price_per_million: Decimal | None

    @property
    def credentials_ready(self) -> bool:
        """只有密钥和模型都存在时，才允许初始化真实客户端。"""
        return bool(self.api_key and self.model)

    @property
    def prices_ready(self) -> bool:
        """输入、输出单价必须同时存在，才能报告完整调用费用。"""
        return self.input_price_per_million is not None and self.output_price_per_million is not None

    def public_summary(self) -> dict[str, object]:
        """生成不含凭据与完整接口地址的配置摘要。"""
        return {
            "api_key_configured": bool(self.api_key),
            "base_url_configured": bool(self.base_url),
            "model": self.model or "未配置",
            "provider_label": self.provider_label or "未配置",
            "api_mode": self.api_mode,
            "schema_mode": self.schema_mode,
            "timeout_seconds": self.timeout_seconds,
            "prices_configured": self.prices_ready,
        }


def _optional_text(values: Mapping[str, str], name: str) -> str | None:
    """把空白环境变量统一转换为 ``None``。"""
    value = values.get(name, "").strip()
    return value or None


def _positive_decimal(values: Mapping[str, str], name: str) -> Decimal | None:
    """读取非负单价；空值表示这次实验不计算费用。"""
    value = _optional_text(values, name)
    if value is None:
        return None
    try:
        price = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"{name} 必须是有效数字。") from exc
    if price < 0:
        raise ValueError(f"{name} 不能为负数。")
    return price


def load_settings(
    env_path: Path = DEFAULT_ENV_PATH,
    environ: Mapping[str, str] | None = None,
) -> LLMSettings:
    """读取并校验配置。

    当 ``environ`` 为 ``None`` 时，先加载项目本地 ``.env``，再读取进程环境；
    ``override=False`` 让显式进程环境优先。测试传入字典时不会读取真实 ``.env``。
    """
    if environ is None:
        load_dotenv(dotenv_path=env_path, override=False)
        values: Mapping[str, str] = os.environ
    else:
        values = environ

    api_mode_value = values.get("MATH_LLM_API_MODE", "responses").strip() or "responses"
    schema_mode_value = values.get("MATH_LLM_SCHEMA_MODE", "prompt").strip() or "prompt"
    if api_mode_value not in API_MODES:
        raise ValueError("MATH_LLM_API_MODE 必须是 responses 或 chat_completions。")
    if schema_mode_value not in SCHEMA_MODES:
        raise ValueError("MATH_LLM_SCHEMA_MODE 必须是 prompt 或 native。")

    timeout_text = values.get("MATH_LLM_TIMEOUT_SECONDS", "60").strip() or "60"
    try:
        timeout_seconds = float(timeout_text)
    except ValueError as exc:
        raise ValueError("MATH_LLM_TIMEOUT_SECONDS 必须是有效数字。") from exc
    if timeout_seconds <= 0:
        raise ValueError("MATH_LLM_TIMEOUT_SECONDS 必须大于 0。")

    input_price = _positive_decimal(values, "MATH_LLM_INPUT_PRICE_PER_MILLION")
    output_price = _positive_decimal(values, "MATH_LLM_OUTPUT_PRICE_PER_MILLION")
    if (input_price is None) != (output_price is None):
        raise ValueError("输入与输出单价需要同时配置，或同时留空。")

    return LLMSettings(
        api_key=_optional_text(values, "MATH_LLM_API_KEY"),
        base_url=_optional_text(values, "MATH_LLM_BASE_URL"),
        model=_optional_text(values, "MATH_LLM_MODEL"),
        provider_label=_optional_text(values, "MATH_LLM_PROVIDER_LABEL"),
        api_mode=cast(ApiMode, api_mode_value),
        schema_mode=cast(SchemaMode, schema_mode_value),
        timeout_seconds=timeout_seconds,
        input_price_per_million=input_price,
        output_price_per_million=output_price,
    )


def require_execution_settings(settings: LLMSettings) -> None:
    """在真实调用前检查必要配置，但错误信息不包含任何密钥细节。"""
    missing: list[str] = []
    if not settings.api_key:
        missing.append("MATH_LLM_API_KEY")
    if not settings.model:
        missing.append("MATH_LLM_MODEL")
    if missing:
        raise ValueError("真实调用所需配置尚未完成：" + "、".join(missing) + "。")


def require_model_setting(settings: LLMSettings) -> None:
    """Codex CLI 自行管理认证，因此这一后端只要求项目明确记录模型。"""
    if not settings.model:
        raise ValueError("Codex CLI 实验所需配置尚未完成：MATH_LLM_MODEL。")

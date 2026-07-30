"""检验真实调用配置的默认值、非法值和脱敏摘要。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from settings import load_settings, require_execution_settings  # noqa: E402


class SettingsTests(unittest.TestCase):
    def test_public_summary_never_contains_secrets_or_url(self) -> None:
        settings = load_settings(environ={
            "MATH_LLM_API_KEY": "secret-value",
            "MATH_LLM_BASE_URL": "https://provider.example/v1?token=secret",
            "MATH_LLM_MODEL": "model-for-test",
        })
        summary_text = str(settings.public_summary())
        self.assertNotIn("secret-value", summary_text)
        self.assertNotIn("provider.example", summary_text)
        self.assertTrue(settings.public_summary()["api_key_configured"])
        self.assertTrue(settings.public_summary()["base_url_configured"])

    def test_invalid_modes_and_partial_prices_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "API_MODE"):
            load_settings(environ={"MATH_LLM_API_MODE": "automatic"})
        with self.assertRaisesRegex(ValueError, "同时配置"):
            load_settings(environ={"MATH_LLM_INPUT_PRICE_PER_MILLION": "1.5"})

    def test_execution_requires_key_and_model_without_revealing_key_details(self) -> None:
        settings = load_settings(environ={"MATH_LLM_API_KEY": ""})
        with self.assertRaisesRegex(ValueError, "MATH_LLM_API_KEY") as context:
            require_execution_settings(settings)
        self.assertNotIn("长度", str(context.exception))


if __name__ == "__main__":
    unittest.main()

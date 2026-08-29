"""阶段 D 严格配置和阶段 C 冻结数据边界测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tiny_tf_gpt.experiments.stage_d import (
    load_prepared_stage_d_data,
    load_stage_d_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "stage_d_bigram.json"


class StageDConfigTests(unittest.TestCase):
    def test_project_config_is_valid_and_frozen(self) -> None:
        config = load_stage_d_config(CONFIG)
        self.assertEqual(config.vocabulary_size, 66)
        self.assertEqual(config.generation_temperatures, (0.0, 0.5, 1.0, 1.5))

    def test_unknown_field_is_rejected(self) -> None:
        data = json.loads(CONFIG.read_text(encoding="utf-8"))
        data["typo"] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown"):
                load_stage_d_config(path)

    def test_invalid_temperature_and_hash_are_rejected(self) -> None:
        data = json.loads(CONFIG.read_text(encoding="utf-8"))
        data["generation_temperatures"] = [0, -1]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "temperature"):
                load_stage_d_config(path)
        data = json.loads(CONFIG.read_text(encoding="utf-8"))
        data["source_sha256"] = "bad"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_stage_d_config(path)

    def test_real_stage_c_contract_and_windows_match(self) -> None:
        config = load_stage_d_config(CONFIG)
        data = load_prepared_stage_d_data(ROOT, config)
        self.assertEqual(data.tokenizer.vocabulary_size, 66)
        self.assertEqual(
            [len(data.windows[name].inputs) for name in ("train", "validation", "test")],
            [15684, 870, 870],
        )

    def test_changed_fingerprint_is_rejected(self) -> None:
        data = json.loads(CONFIG.read_text(encoding="utf-8"))
        data["clean_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            config = load_stage_d_config(path)
            with self.assertRaisesRegex(ValueError, "契约"):
                load_prepared_stage_d_data(ROOT, config)


if __name__ == "__main__":
    unittest.main()

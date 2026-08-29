"""阶段 E 冻结配置测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tiny_tf_gpt.experiments.stage_e import load_stage_e_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "stage_e_attention.json"


class StageEConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    def _load_modified(self, update: dict[str, object]) -> object:
        data = dict(self.data)
        data.update(update)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return load_stage_e_config(path)

    def test_project_config_is_frozen(self) -> None:
        config = load_stage_e_config(CONFIG_PATH)
        self.assertEqual(config.experiment_id, "stage-e-causal-attention-v1")
        self.assertEqual((config.d_model, config.num_heads, config.head_dim), (64, 4, 16))
        self.assertEqual(4 * config.d_model**2, 16384)
        self.assertFalse(config.use_bias)

    def test_unknown_and_missing_fields_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._load_modified({"unknown": 1})
        data = dict(self.data)
        del data["head_dim"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_stage_e_config(path)

    def test_non_divisible_heads_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._load_modified({"d_model": 63})

    def test_inconsistent_head_dim_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._load_modified({"head_dim": 8})

    def test_invalid_dropout_and_tolerance_are_rejected(self) -> None:
        for value in (-0.1, 1.0, float("inf")):
            with self.subTest(dropout=value), self.assertRaises(ValueError):
                self._load_modified({"dropout_rate": value})
        with self.assertRaises(ValueError):
            self._load_modified({"comparison_atol": 0})

    def test_boolean_integer_and_nonboolean_bias_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._load_modified({"num_heads": True})
        with self.assertRaises(TypeError):
            self._load_modified({"use_bias": 0})


if __name__ == "__main__":
    unittest.main()

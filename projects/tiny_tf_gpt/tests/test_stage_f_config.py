"""阶段 F 冻结配置与参数量公式测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tiny_tf_gpt.experiments.stage_f import (
    expected_parameter_breakdown,
    load_stage_f_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "stage_f_decoder.json"


class StageFConfigTests(unittest.TestCase):
    def test_project_config_and_parameter_formula_are_frozen(self) -> None:
        config = load_stage_f_config(CONFIG)
        self.assertEqual(config.vocabulary_size, 66)
        self.assertEqual(config.context_length, 128)
        self.assertEqual(config.d_model, 128)
        self.assertEqual(config.num_heads, 4)
        self.assertEqual(config.num_layers, 4)
        self.assertEqual(expected_parameter_breakdown(config)["total"], 824_576)

    def _invalid(self, mutate) -> None:
        data = json.loads(CONFIG.read_text(encoding="utf-8"))
        mutate(data)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises((TypeError, ValueError)):
                load_stage_f_config(path)

    def test_unknown_missing_and_boolean_integer_are_rejected(self) -> None:
        self._invalid(lambda data: data.__setitem__("unknown", 1))
        self._invalid(lambda data: data.pop("d_model"))
        self._invalid(lambda data: data.__setitem__("num_layers", True))

    def test_invalid_heads_dimensions_and_lengths_are_rejected(self) -> None:
        self._invalid(lambda data: data.__setitem__("num_heads", 3))
        self._invalid(lambda data: data.__setitem__("head_dim", 31))
        self._invalid(lambda data: data.__setitem__("d_ff", 128))
        self._invalid(lambda data: data.__setitem__("demo_sequence_length", 129))

    def test_invalid_rates_epsilon_activation_and_tying_are_rejected(self) -> None:
        self._invalid(lambda data: data.__setitem__("embedding_dropout_rate", 1.0))
        self._invalid(lambda data: data.__setitem__("attention_dropout_rate", float("nan")))
        self._invalid(lambda data: data.__setitem__("layer_norm_epsilon", 0.0))
        self._invalid(lambda data: data.__setitem__("activation", "relu"))
        self._invalid(lambda data: data.__setitem__("tie_token_embeddings", True))

    def test_bad_vocabulary_contract_is_rejected(self) -> None:
        self._invalid(lambda data: data.__setitem__("vocabulary_size", 1))
        self._invalid(lambda data: data.__setitem__("vocabulary_fingerprint", "not-a-hash"))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tiny_tf_gpt.config import load_stage_b_config


class StageBConfigTests(unittest.TestCase):
    def _valid_data(self) -> dict[str, object]:
        return {
            "schema_version": "tiny_tf_gpt.stage_b.v1",
            "seed": 7,
            "sample_count": 20,
            "test_stride": 4,
            "batch_size": 6,
            "epochs": 10,
            "learning_rate": 0.05,
            "feature_scale": 2.0,
            "enable_op_determinism": True,
        }

    def _write(self, data: dict[str, object]) -> Path:
        temporary = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json", delete=False)
        with temporary:
            json.dump(data, temporary)
        return Path(temporary.name)

    def test_loads_valid_stage_b_config(self) -> None:
        path = self._write(self._valid_data())
        self.addCleanup(path.unlink, missing_ok=True)
        config = load_stage_b_config(path)
        self.assertEqual(config.sample_count, 20)
        self.assertEqual(config.batch_size, 6)

    def test_rejects_boolean_integer_field(self) -> None:
        data = self._valid_data()
        data["batch_size"] = True
        path = self._write(data)
        self.addCleanup(path.unlink, missing_ok=True)
        with self.assertRaises(TypeError):
            load_stage_b_config(path)

    def test_rejects_zero_feature_scale(self) -> None:
        data = self._valid_data()
        data["feature_scale"] = 0.0
        path = self._write(data)
        self.addCleanup(path.unlink, missing_ok=True)
        with self.assertRaises(ValueError):
            load_stage_b_config(path)


if __name__ == "__main__":
    unittest.main()

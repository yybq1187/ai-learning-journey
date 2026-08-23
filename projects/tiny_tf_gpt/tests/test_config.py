from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tiny_tf_gpt.config import load_environment_config


class EnvironmentConfigTests(unittest.TestCase):
    def _write(self, data: dict[str, object]) -> Path:
        temporary = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json", delete=False)
        with temporary:
            json.dump(data, temporary)
        return Path(temporary.name)

    def _valid_data(self) -> dict[str, object]:
        return {
            "schema_version": "tiny_tf_gpt.environment.v1",
            "seed": 7,
            "matrix_size": 32,
            "linear_regression_steps": 10,
            "linear_regression_learning_rate": 0.05,
            "enable_op_determinism": True,
        }

    def test_loads_valid_config(self) -> None:
        path = self._write(self._valid_data())
        self.addCleanup(path.unlink, missing_ok=True)
        config = load_environment_config(path)
        self.assertEqual(config.seed, 7)
        self.assertEqual(config.matrix_size, 32)

    def test_rejects_unknown_field(self) -> None:
        data = self._valid_data()
        data["unexpected"] = "value"
        path = self._write(data)
        self.addCleanup(path.unlink, missing_ok=True)
        with self.assertRaisesRegex(ValueError, "unknown"):
            load_environment_config(path)

    def test_rejects_invalid_learning_rate(self) -> None:
        data = self._valid_data()
        data["linear_regression_learning_rate"] = 0.0
        path = self._write(data)
        self.addCleanup(path.unlink, missing_ok=True)
        with self.assertRaises(ValueError):
            load_environment_config(path)


if __name__ == "__main__":
    unittest.main()

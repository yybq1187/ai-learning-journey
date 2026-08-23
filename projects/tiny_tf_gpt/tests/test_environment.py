from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tiny_tf_gpt.config import EnvironmentConfig
from tiny_tf_gpt.environment import build_environment_report, write_json_report


class EnvironmentReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = EnvironmentConfig(
            schema_version="tiny_tf_gpt.environment.v1",
            seed=11,
            matrix_size=16,
            linear_regression_steps=4,
            linear_regression_learning_rate=0.05,
            enable_op_determinism=True,
        )
        cls.report = build_environment_report(cls.config)

    def test_cpu_probe_performs_real_update(self) -> None:
        cpu_probe = self.report["probes"]["cpu"]
        self.assertEqual(cpu_probe["status"], "passed")
        self.assertTrue(cpu_probe["actual_device_matches_request"])
        self.assertTrue(cpu_probe["finite_values"])
        self.assertTrue(cpu_probe["parameter_updated"])

    def test_report_contains_no_home_path(self) -> None:
        serialized = json.dumps(self.report, ensure_ascii=False)
        self.assertNotIn(str(Path.home()), serialized)
        self.assertNotIn("Authorization", serialized)
        self.assertNotIn("api_key", serialized.lower())

    def test_report_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            write_json_report(self.report, path)
            loaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["schema_version"], "tiny_tf_gpt.environment_report.v1")
        self.assertTrue(loaded["summary"]["required_probes_passed"])


if __name__ == "__main__":
    unittest.main()

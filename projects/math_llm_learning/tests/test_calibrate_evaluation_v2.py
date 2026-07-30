"""离线校准报告的确定性与网络隔离测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from calibrate_evaluation_v2 import run_calibration  # noqa: E402


class CalibrationTests(unittest.TestCase):
    def test_regression_consistency_reaches_locked_threshold(self) -> None:
        report = run_calibration()
        self.assertGreaterEqual(report["case_count"], 20)
        self.assertGreaterEqual(report["consistency"], 0.95)
        self.assertTrue(report["acceptance_passed"])

    def test_calibration_never_opens_network_socket(self) -> None:
        with patch("socket.socket", side_effect=AssertionError("offline calibration attempted network access")):
            report = run_calibration()
        self.assertTrue(report["acceptance_passed"])


if __name__ == "__main__":
    unittest.main()

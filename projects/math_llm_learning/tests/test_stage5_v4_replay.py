"""阶段五 v4 回放的只读与非替代边界测试。"""

from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stage5_v4_replay import STAGE5_RESULTS, STAGE5_SUMMARY, build_replay  # noqa: E402


class StageFiveV4ReplayTests(unittest.TestCase):
    def test_replay_is_offline_read_only_and_cannot_replace_frozen_metric(self) -> None:
        before = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (STAGE5_RESULTS, STAGE5_SUMMARY)
        }
        report = build_replay()
        after = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (STAGE5_RESULTS, STAGE5_SUMMARY)
        }
        self.assertEqual(before, after)
        self.assertTrue(report["created_after_stage5_result_inspection"])
        self.assertFalse(report["replaces_stage5_frozen_metrics"])
        self.assertEqual(0, report["model_calls"])
        self.assertFalse(report["reads_raw_logs"])
        self.assertEqual({"numerator": 8, "denominator": 10, "ratio": 0.8}, report["stage5_frozen_tool_consistency"])
        self.assertEqual(10, len(report["details"]))


if __name__ == "__main__":
    unittest.main()

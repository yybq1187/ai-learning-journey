"""阶段六公开报告的计数、分层指标和脱敏边界测试。"""

from __future__ import annotations

import json
import sys
import unittest
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stage6_reporting import build_public_rows, build_summary  # noqa: E402


class StageSixReportingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = build_public_rows()
        cls.summary = build_summary(cls.rows)

    def test_public_rows_match_frozen_matrix(self) -> None:
        self.assertEqual(50, len(self.rows))
        self.assertEqual(50, len({(row["experiment_id"], row["task_id"], row["variant"]) for row in self.rows}))
        self.assertEqual(
            {"baseline_v4": 20, "retrieval_v4": 20, "retrieval_tool_v4": 10},
            dict(Counter(row["variant"] for row in self.rows)),
        )

    def test_public_rows_exclude_raw_and_private_fields(self) -> None:
        serialized = json.dumps(self.rows, ensure_ascii=False)
        for forbidden in (
            "raw_response", "request_id", "reference_value", "tool_contract",
            "expected_source_ids", "C:\\Users\\", "E:\\work\\project",
            "Bearer ", "Authorization",
        ):
            self.assertNotIn(forbidden, serialized)

    def test_summary_keeps_metrics_separate(self) -> None:
        self.assertEqual(50, self.summary["call_success_count"])
        self.assertEqual(50, self.summary["structure_pass_count"])
        self.assertEqual(10, self.summary["variants"]["retrieval_tool_v4"]["tool_execution_passed"]["denominator"])
        self.assertEqual(20, self.summary["retrieval_recall_at_3"]["denominator"])
        self.assertEqual(10, len(self.summary["robustness_pairs"]))
        self.assertEqual("not_manually_reviewed", self.summary["explanation_review_status"])


if __name__ == "__main__":
    unittest.main()

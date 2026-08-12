"""阶段五支持审核、结果后诊断与阶段四只读回放测试。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from audit_stage5_citations import build_reviews, validate_reviews
from replay_stage4_with_v3 import build_replay
from stage5_experiment import DEFAULT_PUBLIC_RESULTS
from stage5_posthoc_diagnostics import build_diagnostic


class StageFiveResultAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = [json.loads(line) for line in DEFAULT_PUBLIC_RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_ai_assisted_review_covers_thirty_retrieval_items(self) -> None:
        reviews = build_reviews(self.rows)
        self.assertEqual([], validate_reviews(reviews, self.rows))
        self.assertEqual(30, len({(row["task_id"], row["variant"]) for row in reviews}))
        self.assertTrue(all(row["review_method"] == "ai_assisted_non_independent" for row in reviews))

    def test_posthoc_diagnostic_cannot_replace_frozen_metric(self) -> None:
        report = build_diagnostic()
        self.assertTrue(report["created_after_result_inspection"])
        self.assertFalse(report["replaces_frozen_metrics"])
        self.assertEqual({"numerator": 8, "denominator": 10}, report["frozen_metric"])
        self.assertEqual({"numerator": 10, "denominator": 10}, report["posthoc_diagnostic"])

    def test_stage4_replay_is_offline_and_read_only(self) -> None:
        with patch("socket.socket", side_effect=AssertionError("回放打开了网络")):
            report = build_replay()
        self.assertEqual(35, report["record_count"])
        self.assertEqual(0, report["model_calls"])
        self.assertFalse(report["raw_logs_read"])
        self.assertFalse(report["replaces_frozen_metrics"])


if __name__ == "__main__":
    unittest.main()

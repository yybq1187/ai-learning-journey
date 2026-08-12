"""阶段二再审计应完整、稳定且保留冲突。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from reaudit_stage2_results import run_reaudit  # noqa: E402


class StageTwoReauditTests(unittest.TestCase):
    def test_all_twenty_real_results_are_audited(self) -> None:
        records, summary = run_reaudit()
        self.assertEqual(len(records), 20)
        self.assertEqual(summary["record_count"], 20)
        self.assertEqual(len({(row["task_id"], row["variant"]) for row in records}), 20)

    def test_known_model_error_is_separated_from_evaluator_errors(self) -> None:
        records, summary = run_reaudit()
        coin_baseline = next(row for row in records if row["task_id"] == "s2-task-007" and row["variant"] == "baseline")
        coin_retrieval = next(row for row in records if row["task_id"] == "s2-task-007" and row["variant"] == "retrieval")
        self.assertEqual(coin_baseline["final_audit"]["mathematical_status"], "incorrect")
        self.assertEqual(coin_baseline["final_audit"]["failure_origin"], "model")
        self.assertEqual(coin_retrieval["final_audit"]["mathematical_status"], "correct")
        self.assertGreater(summary["overall"]["evaluator_origin_failures"], summary["overall"]["model_origin_failures"])

    def test_retrieval_citations_are_reviewed_for_support(self) -> None:
        records, _ = run_reaudit()
        retrieval = [row for row in records if row["variant"] == "retrieval"]
        self.assertTrue(all(row["final_audit"]["citation_support_status"] in {"supported", "weak", "unrelated"} for row in retrieval))


if __name__ == "__main__":
    unittest.main()

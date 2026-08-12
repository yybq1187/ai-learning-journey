"""阶段三人工复核应完整覆盖 40 条真实结果。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from audit_stage3_results import audit_records  # noqa: E402


class Stage3ManualAuditTests(unittest.TestCase):
    def test_all_results_are_audited_once(self) -> None:
        rows, summary = audit_records()
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({(row["task_id"], row["variant"]) for row in rows}), 40)
        self.assertEqual(summary["mathematical_status_counts"], {"correct": 40})

    def test_retrieval_support_distinguishes_id_validity_from_content(self) -> None:
        rows, summary = audit_records()
        retrieval = [row for row in rows if row["variant"] == "retrieval"]
        self.assertEqual(len(retrieval), 20)
        self.assertEqual(summary["retrieval_citation_support_counts"], {
            "supported": 14, "unrelated": 3, "weak": 3,
        })
        self.assertEqual(
            next(row for row in retrieval if row["task_id"] == "s3-statistics-03")["citation_support_status"],
            "unrelated",
        )

    def test_explanation_rigor_remains_unreviewed(self) -> None:
        rows, summary = audit_records()
        explanation = [row for row in rows if row["task_type"] == "explanation"]
        self.assertEqual(len(explanation), 10)
        self.assertTrue(all(row["explanation_rigor_status"] == "not_reviewed" for row in explanation))
        self.assertFalse(summary["manual_explanation_rigor_reviewed"])


if __name__ == "__main__":
    unittest.main()

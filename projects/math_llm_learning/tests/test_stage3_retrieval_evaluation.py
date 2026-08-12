"""阶段三检索诊断的数据泄漏边界和稳定计数测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retrieval import BM25Index  # noqa: E402
from stage3_retrieval_evaluation import evaluate  # noqa: E402


class Stage3RetrievalEvaluationTests(unittest.TestCase):
    def test_twenty_tasks_receive_three_results(self) -> None:
        report = evaluate()
        self.assertEqual(report["task_count"], 20)
        self.assertTrue(all(len(item["top_results"]) == 3 for item in report["details"]))
        self.assertGreaterEqual(report["recall_at_k"], 0)
        self.assertLessEqual(report["recall_at_k"], 1)

    def test_query_never_contains_reference_or_expected_ids(self) -> None:
        observed: list[str] = []
        original = BM25Index.search

        def spy(index, query, top_k=3):
            observed.append(query)
            return original(index, query, top_k)

        with patch.object(BM25Index, "search", spy):
            report = evaluate()
        self.assertEqual(len(observed), 20)
        for query, item in zip(observed, report["details"]):
            self.assertEqual(query, item["question"])
            self.assertTrue(all(source_id not in query for source_id in item["expected_source_ids"]))


if __name__ == "__main__":
    unittest.main()

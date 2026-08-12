"""测试阶段四语料规模、检索冻结和题面查询边界。"""

from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from corpus import load_and_validate_corpus  # noqa: E402
from retrieval import BM25Index  # noqa: E402
from stage4_retrieval import evaluate_stage4_retrieval  # noqa: E402


class StageFourRetrievalTests(unittest.TestCase):
    def test_corpus_is_exactly_forty_and_balanced(self) -> None:
        validation = load_and_validate_corpus()
        self.assertEqual(validation.errors, [])
        self.assertEqual(len(validation.records), 40)
        self.assertEqual(Counter(record["topic"] for record in validation.records), Counter({
            "algebra": 8, "calculus": 8, "linear_algebra": 8,
            "probability": 8, "statistics": 8,
        }))

    def test_fixed_evaluation_receives_three_results_and_hashes(self) -> None:
        report = evaluate_stage4_retrieval()
        self.assertEqual(report["corpus_count"], 40)
        self.assertEqual(report["fixed_evaluation"]["task_count"], 15)
        self.assertTrue(all(len(item["top_results"]) == 3 for item in report["fixed_evaluation"]["details"]))
        self.assertEqual(len(report["corpus_sha256"]), 64)
        self.assertEqual(len(report["expectations_sha256"]), 64)

    def test_queries_are_exactly_task_questions(self) -> None:
        seen_queries: list[str] = []
        original = BM25Index.search

        def capture(index, query, top_k=3):
            seen_queries.append(query)
            return original(index, query, top_k)

        with patch.object(BM25Index, "search", capture):
            report = evaluate_stage4_retrieval()
        expected_questions = [
            item["question"] for group in ("development_calibration", "fixed_evaluation")
            for item in report[group]["details"]
        ]
        self.assertEqual(seen_queries, expected_questions)
        self.assertTrue(all("reference_answer" not in query for query in seen_queries))


if __name__ == "__main__":
    unittest.main()

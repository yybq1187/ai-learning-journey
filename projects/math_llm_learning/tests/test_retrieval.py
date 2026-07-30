"""检验混合分词、BM25 稳定排序、答案隔离和 Recall@3。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from corpus import load_and_validate_corpus  # noqa: E402
from retrieval import BM25Index, evaluate_retrieval, tokenize  # noqa: E402
from task_data import DEFAULT_DATA_PATH, load_and_validate_tasks  # noqa: E402


class RetrievalTests(unittest.TestCase):
    def test_tokenizer_emits_chinese_unigrams_bigrams_and_english_words(self) -> None:
        tokens = tokenize("线性 Algebra 2x")
        self.assertIn("线", tokens)
        self.assertIn("线性", tokens)
        self.assertIn("algebra", tokens)
        self.assertIn("2", tokens)
        self.assertIn("x", tokens)

    def test_question_only_query_ranks_expected_source_in_top_three(self) -> None:
        tasks = load_and_validate_tasks(DEFAULT_DATA_PATH).records
        corpus = load_and_validate_corpus().records
        index = BM25Index(corpus)
        first = index.search(tasks[0]["question"], 3)
        second = index.search(tasks[0]["question"], 3)
        self.assertEqual([item.source_id for item in first], [item.source_id for item in second])
        self.assertIn("openstax-algebra-linear-equation", [item.source_id for item in first])
        query = tasks[0]["question"]
        self.assertNotIn(tasks[0]["evaluation"]["reference_answer"], query)

    def test_fixed_retrieval_recall_is_complete_at_three(self) -> None:
        report = evaluate_retrieval()
        self.assertEqual(report["task_count"], 10)
        self.assertEqual(report["top_k"], 3)
        self.assertEqual(report["recall_at_k"], 1.0)
        self.assertTrue(all(task["hit"] for task in report["tasks"]))


if __name__ == "__main__":
    unittest.main()

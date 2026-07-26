"""Tests for split construction, SQL observations, answer checks, and training smoke runs."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from answer_verifier import verify_answer  # noqa: E402
from build_task_database import build_database, query_observations  # noqa: E402
from data_io import DEFAULT_DATA_PATH, load_and_validate_jsonl  # noqa: E402
from split_tasks import create_split  # noqa: E402

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
if TORCH_AVAILABLE:
    from train_topic_classifier import train  # noqa: E402


class StageOneWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        validation = load_and_validate_jsonl(DEFAULT_DATA_PATH)
        assert not validation.errors
        cls.records = validation.records

    def test_family_aware_split_is_stable_and_balanced(self) -> None:
        first = create_split(self.records)
        second = create_split(self.records)
        self.assertEqual(first, second)
        self.assertEqual(Counter(record["split"] for record in first), {"train": 60, "validation": 20, "test": 20})
        for topic in {record["topic"] for record in first}:
            self.assertEqual(Counter(record["split"] for record in first if record["topic"] == topic), {"train": 12, "validation": 4, "test": 4})
        families = {(record["topic"], record["template_family"]): record["split"] for record in first}
        self.assertEqual(len(families), 25)

    def test_sqlite_observations_match_source_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "tasks.sqlite"; build_database(self.records, database)
            observations = query_observations(database, "probability")
        self.assertEqual(observations["task_count"], 100)
        self.assertEqual(observations["topic_counts"]["probability"], 20)
        self.assertEqual(observations["rubric_keyword_count"], 40)

    def test_exact_and_rubric_verification(self) -> None:
        exact = next(record for record in self.records if record["answer_kind"] == "exact")
        self.assertTrue(verify_answer(exact, "  " + exact["reference_answer"] + " ")["passed"])
        self.assertFalse(verify_answer(exact, "not the expected answer")["passed"])
        rubric = next(record for record in self.records if record["answer_kind"] == "keyword_rubric")
        self.assertTrue(verify_answer(rubric, "，".join(rubric["required_keywords"]))["passed"])
        self.assertFalse(verify_answer(rubric, rubric["required_keywords"][0])["passed"])
        self.assertFalse(verify_answer(rubric, "")["passed"])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required for the training smoke test")
    def test_cpu_training_smoke_run_writes_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = {"seed": 7, "epochs": 2, "learning_rate": 0.03, "batch_size": 16}
            summary = train(create_split(self.records), config, Path(directory) / "reports", Path(directory) / "artifacts")
        self.assertEqual(summary["dataset_sizes"], {"train": 60, "validation": 20, "test": 20})
        self.assertGreaterEqual(summary["test_accuracy"], 0.0)
        self.assertLessEqual(summary["test_accuracy"], 1.0)

"""Tests for the second-week Pandas analysis."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analyze_tasks import build_analysis, write_analysis_artifacts  # noqa: E402
from data_io import DEFAULT_DATA_PATH, load_and_validate_jsonl  # noqa: E402


class TaskAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        validation = load_and_validate_jsonl(DEFAULT_DATA_PATH)
        assert not validation.errors
        cls.records = validation.records

    def test_analysis_counts_match_the_learning_sample(self) -> None:
        analysis = build_analysis(self.records)
        self.assertEqual(analysis["data_quality"], {
            "task_count": 20,
            "unique_id_count": 20,
            "missing_value_count": 0,
            "duplicate_id_count": 0,
        })
        self.assertEqual(analysis["distributions"]["topic"], {
            "algebra": 4,
            "calculus": 4,
            "linear_algebra": 4,
            "probability": 4,
            "statistics": 4,
        })
        self.assertEqual(analysis["distributions"]["difficulty"], {"easy": 5, "medium": 10, "hard": 5})

    def test_artifact_writer_creates_report_and_charts(self) -> None:
        analysis = build_analysis(self.records)
        with tempfile.TemporaryDirectory() as directory:
            written = write_analysis_artifacts(analysis, Path(directory))
            self.assertEqual(len(written), 3)
            self.assertTrue(all(path.is_file() for path in written))
            self.assertGreater(written[0].stat().st_size, 100)
            self.assertTrue(all(path.stat().st_size > 1_000 for path in written[1:]))


if __name__ == "__main__":
    unittest.main()

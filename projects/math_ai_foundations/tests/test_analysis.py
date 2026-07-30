"""检验阶段一 Pandas 分析的计数与公开产物。"""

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
    def setUp(self) -> None:
        validation = load_and_validate_jsonl(DEFAULT_DATA_PATH)
        self.assertEqual(validation.errors, [])
        self.records = validation.records

    def test_analysis_counts_match_the_stage_one_sample(self) -> None:
        analysis = build_analysis(self.records)
        self.assertEqual(analysis["data_quality"], {
            "task_count": 100,
            "unique_id_count": 100,
            "missing_value_count": 0,
            "duplicate_id_count": 0,
            "duplicate_question_count": 0,
        })
        self.assertEqual(analysis["distributions"]["topic"], {topic: 20 for topic in ("algebra", "calculus", "linear_algebra", "probability", "statistics")})

    def test_artifact_writer_creates_report_and_charts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            written = write_analysis_artifacts(build_analysis(self.records), Path(directory))
            self.assertEqual(len(written), 3)
            self.assertTrue(all(path.is_file() for path in written))
            self.assertTrue(all(path.stat().st_size > 1_000 for path in written[1:]))

"""阶段六公开摘要和六张图的产物测试。"""

from __future__ import annotations

import json
import nbformat
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from make_stage6_figures import ARTIFACT_SUMMARY, FIGURES, build_figures, write_artifact_summary  # noqa: E402


class StageSixArtifactTests(unittest.TestCase):
    def test_public_artifact_summary_has_frozen_counts(self) -> None:
        write_artifact_summary()
        report = json.loads(ARTIFACT_SUMMARY.read_text(encoding="utf-8"))
        self.assertEqual(80, report["task_count"])
        self.assertEqual(20, report["formal_task_count"])
        self.assertEqual(10, report["formal_pair_count"])
        self.assertEqual(120, report["regression"]["case_count"])
        self.assertEqual(40, report["evidence_source_count"])
        self.assertEqual(80, report["evidence_unit_count"])

    def test_six_nonempty_stage6_figures_are_generated(self) -> None:
        paths = build_figures()
        self.assertEqual(6, len(paths))
        for path in paths:
            self.assertEqual(FIGURES, path.parent)
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 10_000)

    def test_notebook_is_executed_and_has_no_call_entry(self) -> None:
        notebook_path = PROJECT_ROOT / "notebooks" / "stage6_evaluator_protocol.ipynb"
        notebook = nbformat.read(notebook_path, as_version=4)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertTrue(code_cells)
        self.assertTrue(all(cell.execution_count is not None for cell in code_cells))
        source = "\n".join(cell.source for cell in code_cells)
        for forbidden in (
            "stage6_experiment", "execute_stage6", "call_codex_cli", "load_settings",
            "artifacts/", "artifacts\\", "API_KEY", "Authorization",
        ):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()

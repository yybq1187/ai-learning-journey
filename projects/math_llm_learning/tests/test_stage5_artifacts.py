"""阶段五公开摘要、六张图与已执行 Notebook 的边界测试。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import nbformat


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from make_stage5_figures import build_figures, write_artifact_summary  # noqa: E402


class StageFiveArtifactTests(unittest.TestCase):
    def test_public_artifact_summary_has_balanced_tasks_and_evidence(self) -> None:
        path = write_artifact_summary()
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(60, payload["task_count"])
        self.assertEqual({20}, set(payload["split_counts"].values()))
        self.assertEqual({4}, {
            count for split_counts in payload["split_topic_counts"].values()
            for count in split_counts.values()
        })
        self.assertEqual(40, payload["evidence_source_count"])
        self.assertEqual(80, payload["evidence_unit_count"])
        self.assertEqual({16}, set(payload["evidence_topic_counts"].values()))
        serialized = json.dumps(payload, ensure_ascii=False).lower()
        for forbidden in ("api_key", "reference_value", "concept_groups", "artifacts"):
            self.assertNotIn(forbidden, serialized)

    def test_six_nonempty_figures_are_generated(self) -> None:
        paths = build_figures()
        self.assertEqual(6, len(paths))
        self.assertTrue(all(path.is_file() and path.stat().st_size > 10_000 for path in paths))

    def test_notebook_is_executed_and_has_no_call_entry(self) -> None:
        path = PROJECT_ROOT / "notebooks" / "stage5_robust_evaluation.ipynb"
        self.assertTrue(path.is_file())
        notebook = nbformat.read(path, as_version=4)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertTrue(code_cells)
        self.assertTrue(all(cell.execution_count is not None for cell in code_cells))
        self.assertTrue(any(cell.outputs for cell in code_cells))
        source = "\n".join(cell.source for cell in code_cells).lower()
        for forbidden in (
            "artifacts", ".env", "stage5_experiment", "codex_cli", "--execute",
            "subprocess", "call_codex", "load_settings", "api_key",
        ):
            self.assertNotIn(forbidden, source)
        self.assertIn("reports", source)


if __name__ == "__main__":
    unittest.main()

"""阶段四图表与 Notebook 的公开边界回归测试。"""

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

from make_stage4_figures import build_figures, write_corpus_summary  # noqa: E402


class Stage4ArtifactTests(unittest.TestCase):
    def test_corpus_summary_is_balanced_and_public(self) -> None:
        path = write_corpus_summary()
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["record_count"], 40)
        self.assertEqual(set(payload["topic_counts"].values()), {8})
        serialized = json.dumps(payload, ensure_ascii=False).lower()
        self.assertNotIn("api_key", serialized)
        self.assertNotIn("artifacts", serialized)

    def test_four_nonempty_figures_are_generated(self) -> None:
        paths = build_figures()
        self.assertEqual(len(paths), 4)
        self.assertTrue(all(path.is_file() and path.stat().st_size > 10_000 for path in paths))

    def test_notebook_is_executed_and_cannot_call_model(self) -> None:
        path = PROJECT_ROOT / "notebooks" / "stage4_controlled_tool_workflow.ipynb"
        self.assertTrue(path.is_file())
        notebook = nbformat.read(path, as_version=4)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertTrue(code_cells)
        self.assertTrue(all(cell.execution_count is not None for cell in code_cells))
        self.assertTrue(any(cell.outputs for cell in code_cells))
        source = "\n".join(cell.source for cell in code_cells).lower()
        self.assertNotIn("artifacts", source)
        self.assertNotIn(".env", source)
        self.assertNotIn("stage4_experiment", source)
        self.assertNotIn("codex_cli", source)
        self.assertNotIn("--execute", source)
        self.assertNotIn("subprocess", source)
        self.assertIn("reports", source)


if __name__ == "__main__":
    unittest.main()

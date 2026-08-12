"""阶段三图表和 Notebook 只能读取公开文件。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import nbformat


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from make_stage3_figures import build_figures  # noqa: E402


class Stage3ArtifactTests(unittest.TestCase):
    def test_figures_are_nonempty_png_files(self) -> None:
        paths = build_figures()
        self.assertGreaterEqual(len(paths), 4)
        self.assertTrue(all(path.is_file() and path.stat().st_size > 10_000 for path in paths))

    def test_notebook_contains_outputs_and_no_execution_command(self) -> None:
        path = PROJECT_ROOT / "notebooks" / "stage3_evaluation_validity.ipynb"
        notebook = nbformat.read(path, as_version=4)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertTrue(code_cells)
        self.assertTrue(all(cell.execution_count is not None for cell in code_cells))
        source = "\n".join(cell.source for cell in code_cells)
        self.assertNotIn("--execute", source)
        self.assertNotIn("artifacts/runs", source)
        self.assertNotIn("load_settings", source)


if __name__ == "__main__":
    unittest.main()

"""检验两个 notebook 只读公开文件且保存了执行输出。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import nbformat


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


class NotebookTests(unittest.TestCase):
    def test_notebooks_have_no_api_call_code_and_have_outputs(self) -> None:
        paths = [
            PROJECT_ROOT / "notebooks" / "offline_pipeline.ipynb",
            PROJECT_ROOT / "notebooks" / "paired_experiment_analysis.ipynb",
        ]
        for path in paths:
            self.assertTrue(path.is_file())
            notebook = nbformat.read(path, as_version=4)
            code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
            self.assertNotIn("OpenAI(", code)
            self.assertNotIn("call_llm", code)
            self.assertNotIn("run_experiment", code)
            code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
            self.assertTrue(all(cell.execution_count is not None for cell in code_cells))


if __name__ == "__main__":
    unittest.main()

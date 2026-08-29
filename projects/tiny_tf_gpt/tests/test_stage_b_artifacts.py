from __future__ import annotations

import json
import unittest
from pathlib import Path

import nbformat


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class StageBArtifactTests(unittest.TestCase):
    def test_public_report_has_all_passing_checks_and_no_sensitive_paths(self) -> None:
        path = PROJECT_ROOT / "reports" / "stage_b_foundations_report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["status"], "passed")
        self.assertEqual(report["summary"]["passed_check_count"], report["summary"]["check_count"])
        serialized = json.dumps(report, ensure_ascii=False).lower()
        for forbidden in ("authorization", "api_key", "c:\\users\\", "/home/"):
            self.assertNotIn(forbidden, serialized)

    def test_notebook_is_executed_and_contains_no_error_output(self) -> None:
        path = PROJECT_ROOT / "notebooks" / "01_tensorflow_and_data.ipynb"
        notebook = nbformat.read(path, as_version=4)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertGreaterEqual(len(code_cells), 6)
        self.assertTrue(all(cell.execution_count is not None for cell in code_cells))
        self.assertFalse(
            any(
                output.get("output_type") == "error"
                for cell in code_cells
                for output in cell.get("outputs", [])
            )
        )


if __name__ == "__main__":
    unittest.main()

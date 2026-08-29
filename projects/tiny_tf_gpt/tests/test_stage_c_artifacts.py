"""阶段 C 公开产物边界测试。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]


class StageCArtifactTests(unittest.TestCase):
    def test_report_records_verified_data_without_training_claim(self) -> None:
        report = json.loads((ROOT / "reports" / "stage_c_data_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "verified")
        self.assertFalse(report["boundaries"]["model_trained"])
        self.assertFalse(report["boundaries"]["raw_text_committed"])

    def test_split_counts_and_boundaries_are_exact(self) -> None:
        report = json.loads((ROOT / "reports" / "stage_c_data_report.json").read_text(encoding="utf-8"))
        rows = report["split"]["partitions"]
        self.assertEqual([row["character_count"] for row in rows], [1003854, 55769, 55771])
        self.assertTrue(report["split"]["boundary_checks"]["ordered"])
        self.assertTrue(report["split"]["boundary_checks"]["full_coverage"])

    def test_vocabulary_was_built_from_train_only(self) -> None:
        vocabulary = json.loads(
            (ROOT / "data" / "manifests" / "char_vocabulary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(vocabulary["construction_scope"], "train_only")
        self.assertEqual(vocabulary["entries"][0], {"id": 0, "token": "[UNK]"})
        self.assertEqual(vocabulary["vocabulary_size"], 66)

    def test_public_report_contains_no_text_excerpt_or_absolute_path(self) -> None:
        content = (ROOT / "reports" / "stage_c_data_report.json").read_text(encoding="utf-8")
        lowered = content.lower()
        self.assertNotIn("e:\\", lowered)
        self.assertNotIn("/home/", lowered)
        self.assertNotIn("first citizen:", lowered)

    def test_notebook_is_executed_without_error_outputs(self) -> None:
        notebook = nbformat.read(ROOT / "notebooks" / "02_character_data_pipeline.ipynb", as_version=4)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertTrue(code_cells)
        self.assertTrue(all(cell.execution_count is not None for cell in code_cells))
        self.assertFalse(
            any(output.get("output_type") == "error" for cell in code_cells for output in cell.outputs)
        )

    def test_notebook_does_not_read_raw_data_or_start_training(self) -> None:
        content = (ROOT / "notebooks" / "02_character_data_pipeline.ipynb").read_text(encoding="utf-8")
        self.assertNotIn("data/raw", content)
        self.assertNotIn("model.fit", content)
        self.assertNotIn("download_text_data", content)


if __name__ == "__main__":
    unittest.main()

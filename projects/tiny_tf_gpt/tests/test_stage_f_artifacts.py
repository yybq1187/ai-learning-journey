"""阶段 F 公开报告、Notebook 和图表边界测试。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "stage_f_decoder_report.json"
NOTEBOOK = ROOT / "notebooks" / "05_decoder_only_gpt_architecture.ipynb"


class StageFArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = json.loads(REPORT.read_text(encoding="utf-8"))

    def test_report_is_verified_with_exact_structure(self) -> None:
        self.assertEqual(self.report["status"], "verified")
        self.assertEqual(self.report["actual_parameter_count"], 824_576)
        self.assertEqual(self.report["trainable_variable_count"], 53)
        self.assertTrue(all(self.report["checks"].values()))
        self.assertEqual(self.report["shape_trace"]["logits"], [2, 16, 66])
        self.assertEqual(self.report["maximum_context_logits_shape"], [1, 128, 66])

    def test_report_boundaries_do_not_claim_training(self) -> None:
        boundaries = self.report["boundaries"]
        for name in (
            "external_api_used",
            "raw_or_processed_text_read",
            "data_split_read",
            "stage_d_test_metrics_used",
            "language_model_trained",
            "optimizer_update_performed",
            "weights_persisted",
            "checkpoint_created",
            "is_trained_language_model",
        ):
            self.assertFalse(boundaries[name])
        self.assertTrue(boundaries["is_decoder_only_gpt_architecture"])

    def test_report_has_no_secret_text_or_local_path(self) -> None:
        text = REPORT.read_text(encoding="utf-8").lower()
        for forbidden in (
            "/home/",
            "/mnt/e/",
            "api_key",
            "authorization",
            "request_id",
            "tiny_shakespeare",
            "romeo:",
        ):
            self.assertNotIn(forbidden, text)

    def test_figures_exist_and_are_nonempty(self) -> None:
        for name in (
            "stage_f_decoder_architecture.png",
            "stage_f_parameter_breakdown.png",
        ):
            path = ROOT / "reports" / "figures" / name
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 10_000)

    def test_notebook_is_executed_read_only_and_error_free(self) -> None:
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertTrue(code_cells)
        self.assertTrue(all(cell["execution_count"] is not None for cell in code_cells))
        outputs = [output for cell in code_cells for output in cell.get("outputs", [])]
        self.assertFalse(any(output.get("output_type") == "error" for output in outputs))
        source = "\n".join("".join(cell["source"]) for cell in notebook["cells"]).lower()
        for forbidden in (
            "run_stage_f_decoder",
            "characterdecoderonlygpt",
            "gradienttape",
            "model.fit",
            "data/raw",
            "data/processed",
            "requests.",
        ):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()

"""阶段 E 报告、图表和边界测试。"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "stage_e_attention_report.json"


class StageEArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    def test_report_status_configuration_and_parameter_count(self) -> None:
        self.assertEqual(self.report["status"], "verified")
        self.assertEqual(self.report["parameter_count"], 16384)
        self.assertEqual(self.report["parameter_count"], self.report["expected_parameter_count"])
        self.assertEqual(self.report["configuration"]["d_model"], 64)
        self.assertEqual(self.report["configuration"]["num_heads"], 4)

    def test_formula_causality_gradient_and_keras_checks_pass(self) -> None:
        self.assertTrue(self.report["formula_reference"]["passed"])
        self.assertTrue(self.report["custom_attention"]["passed"])
        self.assertTrue(self.report["gradient_and_dropout"]["passed"])
        self.assertTrue(self.report["keras_semantic_reference"]["passed"])
        self.assertLessEqual(
            self.report["formula_reference"]["output_max_abs_difference"], 1e-6
        )
        self.assertLessEqual(self.report["custom_attention"]["future_attention_max"], 1e-7)

    def test_mask_is_exact_lower_triangle(self) -> None:
        self.assertEqual(
            self.report["causal_mask"]["values"],
            [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]],
        )
        self.assertTrue(self.report["causal_mask"]["applied_before_softmax"])

    def test_boundaries_do_not_claim_training_or_gpt(self) -> None:
        boundaries = self.report["boundaries"]
        self.assertFalse(boundaries["external_api_used"])
        self.assertFalse(boundaries["language_model_trained"])
        self.assertFalse(boundaries["stage_c_data_read"])
        self.assertFalse(boundaries["weights_saved"])
        self.assertFalse(boundaries["is_transformer_block"])
        self.assertFalse(boundaries["is_gpt"])

    def test_two_nonempty_figures_exist(self) -> None:
        for name in ("stage_e_causal_mask.png", "stage_e_attention_weights.png"):
            self.assertGreater((ROOT / "reports" / "figures" / name).stat().st_size, 1000)

    def test_notebook_is_executed_read_only_and_error_free(self) -> None:
        path = ROOT / "notebooks" / "04_causal_self_attention.ipynb"
        notebook = nbformat.read(path, as_version=4)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertTrue(all(cell.execution_count is not None for cell in code_cells))
        self.assertFalse(
            any(
                output.get("output_type") == "error"
                for cell in code_cells
                for output in cell.outputs
            )
        )
        content = path.read_text(encoding="utf-8")
        for forbidden in (
            "run_stage_e_attention",
            "CausalSelfAttention",
            "GradientTape",
            "data/raw",
            "data/processed",
            "model.fit",
        ):
            self.assertNotIn(forbidden, content)

    def test_public_report_contains_no_secret_or_local_path(self) -> None:
        content = REPORT_PATH.read_text(encoding="utf-8")
        windows_path = re.compile(
            r"(?<![A-Za-z0-9_])[A-Za-z]:\\(?:Users|work|projects)\\"
        )
        self.assertIsNone(windows_path.search(content))
        for forbidden in ("/home/", "/mnt/e/", "api_key", "authorization", "request_id"):
            self.assertNotIn(forbidden, content.lower())


if __name__ == "__main__":
    unittest.main()

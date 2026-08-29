"""阶段 D 公开报告、图表、Notebook 与忽略边界测试。"""

from __future__ import annotations

import json
import math
import re
import unittest
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "stage_d_bigram_report.json"


class StageDArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    def test_report_has_real_model_and_frozen_data_contract(self) -> None:
        self.assertEqual(self.report["status"], "experimented")
        self.assertEqual(self.report["model"]["parameter_count"], 4356)
        self.assertEqual(self.report["data_contract"]["window_counts"], {
            "train": 15684, "validation": 870, "test": 870
        })
        self.assertFalse(self.report["data_contract"]["test_used_for_selection"])

    def test_uniform_metrics_match_log_v_and_training_improves(self) -> None:
        initial = self.report["initial_metrics"]["validation"]["loss"]
        final = self.report["final_metrics"]["validation"]["loss"]
        self.assertAlmostEqual(initial, math.log(66), places=5)
        self.assertLess(final, initial)
        self.assertTrue(math.isfinite(self.report["final_metrics"]["test"]["perplexity"]))

    def test_checkpoint_and_test_audit_are_explicit(self) -> None:
        self.assertTrue(self.report["checkpoint"]["stored_in_git_ignored_directory"])
        self.assertLessEqual(self.report["checkpoint"]["restore_max_abs_difference"], 1e-7)
        self.assertEqual(self.report["final_metrics"]["test_evaluation_count"], 1)
        self.assertEqual(self.report["execution_audit"]["total_local_test_evaluations"], 2)
        self.assertFalse(self.report["execution_audit"]["model_or_hyperparameters_changed_after_failure"])

    def test_generation_variants_are_complete_and_bounded(self) -> None:
        samples = self.report["generations"]
        self.assertEqual([row["temperature"] for row in samples], [0.0, 0.5, 1.0, 1.5])
        self.assertTrue(all(row["new_token_count"] == 240 for row in samples))
        self.assertTrue(all(row["text"].startswith("ROMEO:") for row in samples))

    def test_three_nonempty_figures_exist(self) -> None:
        for name in (
            "stage_d_loss_curve.png",
            "stage_d_baseline_comparison.png",
            "stage_d_transition_heatmap.png",
        ):
            self.assertGreater((ROOT / "reports" / "figures" / name).stat().st_size, 1000)

    def test_notebook_is_executed_and_has_no_training_entry(self) -> None:
        path = ROOT / "notebooks" / "03_bigram_language_model.ipynb"
        notebook = nbformat.read(path, as_version=4)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertTrue(all(cell.execution_count is not None for cell in code_cells))
        self.assertFalse(any(
            output.get("output_type") == "error" for cell in code_cells for output in cell.outputs
        ))
        content = path.read_text(encoding="utf-8")
        self.assertNotIn("run_stage_d_bigram", content)
        self.assertNotIn("model.fit", content)
        self.assertNotIn("data/raw", content)

    def test_public_report_contains_no_sensitive_local_fields(self) -> None:
        content = REPORT_PATH.read_text(encoding="utf-8").lower()
        # 不能只搜索 ``e:\\``：生成文本 ``ROMEO:\n`` 的 JSON 转义也会
        # 产生相同三个字符。这里要求盘符前不是单词字符，且后面确实出现
        # 常见绝对目录段，从而检查路径而不是模型恰好生成的正文。
        windows_absolute_path = re.compile(
            r"(?<![a-z0-9_])[a-z]:\\\\(?:users|work|projects|mnt)\\\\",
            flags=re.IGNORECASE,
        )
        self.assertIsNone(windows_absolute_path.search(content))
        for forbidden in ("/home/", "/mnt/e/", "api_key", "authorization", "request_id"):
            self.assertNotIn(forbidden, content)
        self.assertFalse(self.report["boundaries"]["checkpoint_committed"])
        self.assertFalse(self.report["boundaries"]["external_api_used"])


if __name__ == "__main__":
    unittest.main()

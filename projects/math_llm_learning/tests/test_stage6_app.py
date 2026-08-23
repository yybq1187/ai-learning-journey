"""阶段六离线应用和 Notebook 的安全边界测试。"""

from __future__ import annotations

import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from build_stage6_notebook import build_notebook  # noqa: E402
from stage6_app_support import build_task_preview, load_stage6_public_state  # noqa: E402


class StageSixAppTests(unittest.TestCase):
    def test_missing_formal_reports_are_valid_offline_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = load_stage6_public_state(
                results_path=root / "missing.jsonl", summary_path=root / "missing.json"
            )
        self.assertFalse(state["real_experiment_available"])
        self.assertEqual([], state["records"])
        self.assertEqual(20, len(state["tasks"]))

    def test_task_preview_contains_only_model_visible_fields(self) -> None:
        preview = build_task_preview("s6-prot-algebra-01")
        self.assertEqual(
            {"task_id", "topic", "task_type", "question", "answer_type", "allowed_variables"},
            set(preview),
        )
        serialized = json.dumps(preview, ensure_ascii=False)
        for forbidden in ("reference_value", "concept_grammar", "tool_contract", "expected_source"):
            self.assertNotIn(forbidden, serialized)

    def test_notebook_has_no_real_execution_import_or_sensitive_paths(self) -> None:
        notebook = build_notebook()
        code_source = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "code"
        )
        all_source = "\n".join(cell.source for cell in notebook.cells)
        for forbidden in (
            "stage6_experiment", "execute_stage6", "call_codex_cli", "load_settings",
            "artifacts/", "artifacts\\", "API_KEY", "Authorization",
        ):
            self.assertNotIn(forbidden, code_source)
        self.assertIn("阶段六是推理与评测工作流", all_source)

    def test_streamlit_executes_in_bare_offline_mode(self) -> None:
        runpy.run_path(str(PROJECT_ROOT / "app_stage6.py"), run_name="stage6_app_test")


if __name__ == "__main__":
    unittest.main()

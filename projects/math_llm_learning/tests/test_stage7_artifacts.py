"""阶段七公开产物、Notebook 和安全边界验收。"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]


class Stage7ArtifactTests(unittest.TestCase):
    def test_public_results_have_sixty_rows_and_no_private_fields(self):
        path = ROOT / "reports" / "stage7_results.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 60)
        forbidden = {"raw_response", "request_id", "correct_option", "cot_content", "sanitized_error"}
        self.assertTrue(all(forbidden.isdisjoint(row) for row in rows))

    def test_event_report_is_valid_without_private_events(self):
        report = json.loads((ROOT / "reports" / "stage7_event_chain.json").read_text(encoding="utf-8"))
        self.assertTrue(report["chain_valid"]); self.assertEqual(report["event_count"], 600)
        self.assertNotIn("payload", report); self.assertNotIn("stdout", report)

    def test_notebook_is_executed_and_has_no_live_call_code(self):
        notebook = nbformat.read(ROOT / "notebooks" / "stage7_external_evidence_evaluation.ipynb", as_version=4)
        code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
        self.assertNotIn("stage7_experiment", code); self.assertNotIn("--execute", code); self.assertNotIn(".env", code)
        self.assertTrue(any(cell.get("outputs") for cell in notebook.cells if cell.cell_type == "code"))

    def test_seven_figures_exist_and_are_nonempty(self):
        figures = sorted((ROOT / "reports" / "figures" / "stage7").glob("*.png"))
        self.assertEqual(len(figures), 7); self.assertTrue(all(path.stat().st_size > 10_000 for path in figures))

    def test_retrieval_resource_report_is_explicitly_posthoc(self):
        report = json.loads((ROOT / "reports" / "stage7_retrieval_resource_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["created_after_formal_calls"])
        self.assertFalse(report["replaces_frozen_retrieval_metrics"])
        self.assertEqual(set(report["methods"]), {"bm25", "dense", "hybrid"})
        self.assertTrue(all(values["query_latency_ms_p95"] >= 0 for values in report["methods"].values()))

    def test_blind_packet_hides_variant_answer_and_metrics(self):
        rows = [json.loads(line) for line in (ROOT / "reports" / "stage7_blind_review_packet.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 20)
        forbidden = {"variant", "correct_option", "evaluation", "answer_choice_passed", "model"}
        self.assertTrue(all(forbidden.isdisjoint(row) for row in rows))

    def test_public_stage7_files_have_no_obvious_secret_or_absolute_path(self):
        paths = [path for path in ROOT.rglob("*stage7*") if path.is_file() and "artifacts" not in path.parts]
        text = "\n".join(path.read_text(encoding="utf-8", errors="ignore") for path in paths if path.suffix.lower() in {".py", ".md", ".json", ".jsonl", ".txt", ".ipynb"})
        self.assertNotRegex(text, r"(?i)Bearer\s+[A-Za-z0-9._~+/=-]{8,}")
        self.assertNotRegex(text, r"\bsk-[A-Za-z0-9_-]{8,}\b")
        self.assertNotRegex(text, r"[A-Za-z]:\\Users\\[^\\\s]+")
        self.assertNotRegex(text, r"[A-Za-z]:\\work\\project")


if __name__ == "__main__": unittest.main()

"""阶段六复用语料、题面查询和 evidence-unit 上下文测试。"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from stage6_retrieval import evaluate_stage6_pre_freeze_retrieval, retrieve_stage6_task  # noqa: E402
from task_data_v4 import load_and_validate_tasks_v4  # noqa: E402


class StageSixRetrievalTests(unittest.TestCase):
    def test_stage5_corpus_and_evidence_hashes_are_unchanged(self) -> None:
        manifest = json.loads((PROJECT_ROOT / "data" / "stage5_freeze_manifest.json").read_text(encoding="utf-8"))
        for relative in (
            "data/corpus/openstax_chunks.jsonl", "data/corpus/hefferon_chunks.jsonl",
            "data/corpus/evidence_units/openstax_evidence_units.jsonl",
            "data/corpus/evidence_units/hefferon_evidence_units.jsonl",
        ):
            digest = hashlib.sha256((PROJECT_ROOT / relative).read_bytes()).hexdigest()
            self.assertEqual(manifest["file_sha256"][relative], digest)

    def test_query_equals_question_and_context_has_two_units_per_source(self) -> None:
        task = next(task for task in load_and_validate_tasks_v4().records if task["split"] == "protocol_sealed_evaluation")
        contexts = retrieve_stage6_task(task)
        self.assertEqual(3, len(contexts))
        self.assertTrue(all(len(context["evidence_units"]) == 2 for context in contexts))
        report = evaluate_stage6_pre_freeze_retrieval()
        self.assertEqual(60, report["task_count"])
        self.assertTrue(all(row["query_equals_question"] for row in report["rows"]))

    def test_report_contains_no_private_query_fields(self) -> None:
        report = evaluate_stage6_pre_freeze_retrieval()
        serialized = json.dumps(report, ensure_ascii=False)
        for field in ("reference_value", "concept_grammar_id", "tool_contract", "numeric_equivalence_policy"):
            self.assertNotIn(field, serialized)


if __name__ == "__main__":
    unittest.main()

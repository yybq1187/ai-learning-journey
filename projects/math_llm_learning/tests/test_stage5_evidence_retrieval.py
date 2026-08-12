"""阶段五 evidence-unit 侧车、source 级检索与引用归属测试。"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from corpus import DEFAULT_CORPUS_PATHS
from stage5_evidence import load_and_validate_evidence_units
from stage5_retrieval import evaluate_pre_freeze_retrieval
from stage5_support_review import REVIEW_METHOD, SUPPORT_LABELS, validate_support_reviews
from task_data_v3 import load_and_validate_tasks


class StageFiveEvidenceTests(unittest.TestCase):
    def test_forty_sources_eighty_units_and_topic_balance(self) -> None:
        validation = load_and_validate_evidence_units()
        self.assertEqual([], validation.errors)
        self.assertEqual(40, len(validation.records))
        units = [unit for record in validation.records for unit in record["evidence_units"]]
        self.assertEqual(80, len(units))
        self.assertEqual(80, len({unit["evidence_unit_id"] for unit in units}))
        self.assertEqual(
            Counter({topic: 16 for topic in (
                "algebra", "calculus", "linear_algebra", "probability", "statistics"
            )}),
            Counter(record["topic"] for record in validation.records for _ in record["evidence_units"]),
        )

    def test_existing_corpus_hashes_still_match_stage4_freeze(self) -> None:
        manifest = json.loads((PROJECT_ROOT / "data" / "stage4_freeze_manifest.json").read_text(encoding="utf-8"))
        for path in DEFAULT_CORPUS_PATHS:
            relative = path.relative_to(PROJECT_ROOT).as_posix()
            self.assertEqual(manifest["file_sha256"][relative], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_query_is_exact_question_and_each_result_has_two_units(self) -> None:
        report = evaluate_pre_freeze_retrieval()
        self.assertEqual(40, report["task_count"])
        self.assertTrue(all(row["query_equals_question"] for row in report["rows"]))
        self.assertTrue(all(len(row["provided_evidence_unit_ids"]) == 6 for row in report["rows"]))
        task_map = {task["task_id"]: task for task in load_and_validate_tasks().records}
        for row in report["rows"]:
            serialized = json.dumps(row["retrieved_source_ids"], ensure_ascii=False)
            self.assertNotIn(task_map[row["task_id"]]["reference_value"], serialized)

    def test_support_review_contract_distinguishes_all_four_labels(self) -> None:
        records = []
        for index, label in enumerate(sorted(SUPPORT_LABELS), start=1):
            records.append({
                "task_id": f"task-{index}", "variant": "retrieval_v3",
                "source_id": "" if label == "unverifiable" else "source-a",
                "evidence_unit_id": "" if label == "unverifiable" else "source-a#u1",
                "supports": "short_answer", "support_label": label,
                "short_rationale": "按固定 rubric 记录的测试说明。", "review_method": REVIEW_METHOD,
            })
        expected = [(record["task_id"], record["variant"]) for record in records]
        self.assertEqual([], validate_support_reviews(records, expected_experiment_keys=expected))
        records[0]["support_label"] = "correct_citation"
        self.assertTrue(any("标签无效" in error for error in validate_support_reviews(records)))


if __name__ == "__main__":
    unittest.main()

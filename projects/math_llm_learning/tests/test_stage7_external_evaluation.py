"""阶段七外部任务、混合检索、v5 契约、事件链与 60 项 fake 流程。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))

import stage7_experiment
from evaluation_v5 import brier_score, evaluate_answer_v5, expected_calibration_error, mcnemar_exact, paired_bootstrap_accuracy
from llm_api import CallResult
from settings import LLMSettings
from stage6_codex_telemetry import CodexExecutionTelemetry, Stage6CodexOutcome
from stage7_event_store import append_event, load_events, terminal_keys, verify_chain
from stage7_live_support import execute_exploratory, preview_exploratory
from stage7_prompting import render_prompt_v5
from stage7_retrieval import Stage7Retriever, load_stage7_corpus, ranking_metrics
from structured_output_v5 import parse_structured_answer_v5
from task_data_v5 import PRIVATE_FIELDS, evaluation_tasks_v5, load_tasks_v5, model_projection_v5, validate_tasks_v5


class FakeEncoder:
    """为离线测试提供稳定向量；真实模型另做 CPU 冒烟。"""
    def encode(self, texts, *, normalize_embeddings=True, show_progress_bar=False):
        rows = []
        for text in texts:
            vector = np.zeros(32, dtype=float)
            for token in text.casefold().split(): vector[sum(map(ord, token)) % 32] += 1
            norm = np.linalg.norm(vector)
            rows.append(vector / norm if normalize_embeddings and norm else vector)
        return np.asarray(rows)


class Stage7DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = load_tasks_v5(); cls.eval_tasks = evaluation_tasks_v5()
        cls.records, cls.unit_map = load_stage7_corpus()
        cls.contracts = json.loads((ROOT / "data" / "stage7_task_claim_contracts.json").read_text(encoding="utf-8"))

    def test_task_distribution_and_revision(self):
        self.assertEqual(validate_tasks_v5(self.tasks), [])
        self.assertEqual(Counter(t["split"] for t in self.tasks), Counter(development=20, calibration=20, evaluation=20))
        for split in ("development", "calibration", "evaluation"):
            subset = [t for t in self.tasks if t["split"] == split]
            self.assertEqual(Counter(t["topic"] for t in subset), Counter({x: 4 for x in ("algebra", "calculus", "linear_algebra", "probability", "statistics")}))
            self.assertEqual(Counter(t["task_type"] for t in subset), Counter(deterministic=10, concept=10))
        self.assertTrue(all(t["source_revision"] == "b189ec765aa7ed75c8acfea42df31fdae71f97be" for t in self.tasks))

    def test_no_cot_and_no_duplicate_options(self):
        self.assertTrue(all("cot_content" not in task for task in self.tasks))
        self.assertTrue(all(len(task["options"]) == len(set(task["options"])) for task in self.tasks))

    def test_model_projection_hides_answer_and_origin(self):
        projected = model_projection_v5(self.tasks[0])
        self.assertTrue(PRIVATE_FIELDS.isdisjoint(projected))
        self.assertNotIn("correct_option", json.dumps(projected))

    def test_corpus_counts_and_no_historical_source(self):
        self.assertEqual(len(self.records), 60); self.assertEqual(len(self.unit_map), 120)
        self.assertTrue(all(row["source_kind"] == "project_authored_math_fact" for row in self.records))
        self.assertNotIn("openstax", json.dumps(self.records).casefold())
        self.assertTrue(all(len(row["evidence_units"]) == 2 for row in self.records))

    def test_claim_contract_complete(self):
        self.assertEqual(set(self.contracts), {task["task_id"] for task in self.tasks})
        all_claims = {claim for row in self.records for claim in row["claim_ids"]}
        self.assertTrue(all(set(contract["expected_claim_ids"]).issubset(all_claims) for contract in self.contracts.values()))


class Stage7ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = evaluation_tasks_v5()[0]
        cls.records, cls.units = load_stage7_corpus()
        cls.source = cls.records[0]; cls.unit = cls.source["evidence_units"][0]

    def answer(self, citations=None):
        return {"task_id": self.task["task_id"], "selected_option": "A", "answer_value": "A", "short_answer": "A",
                "explanation_summary": "简要说明", "knowledge_points": ["数学"], "confidence_percent": 75,
                "needs_review": False, "citations": citations or [], "tool_evidence_ids": []}

    def test_baseline_valid(self):
        raw = json.dumps(self.answer(), ensure_ascii=False)
        self.assertTrue(parse_structured_answer_v5(raw, task=self.task, variant="baseline_v5", provided_units={}).passed)

    def test_unknown_field_rejected(self):
        answer = self.answer(); answer["extra"] = 1
        self.assertFalse(parse_structured_answer_v5(json.dumps(answer), task=self.task, variant="baseline_v5", provided_units={}).passed)

    def test_confidence_range_rejected_locally(self):
        answer = self.answer(); answer["confidence_percent"] = 101
        self.assertFalse(parse_structured_answer_v5(json.dumps(answer), task=self.task, variant="baseline_v5", provided_units={}).passed)

    def test_retrieval_requires_citation(self):
        self.assertFalse(parse_structured_answer_v5(json.dumps(self.answer()), task=self.task, variant="bm25_v5", provided_units={}).passed)

    def test_claim_must_belong_to_unit(self):
        citation = {"source_id": self.source["source_id"], "evidence_unit_id": self.unit["evidence_unit_id"], "claim_ids": ["unknown"], "supports": "answer_value"}
        provided = {self.unit["evidence_unit_id"]: self.unit}
        self.assertFalse(parse_structured_answer_v5(json.dumps(self.answer([citation])), task=self.task, variant="hybrid_v5", provided_units=provided).passed)

    def test_prompt_does_not_leak_correct_option(self):
        prompt = render_prompt_v5(self.task, "baseline_v5")
        self.assertNotIn('"correct_option"', prompt.user_prompt)
        self.assertNotIn('"cot_content"', prompt.user_prompt)


class Stage7RetrievalAndEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.units = load_stage7_corpus(); cls.retriever = Stage7Retriever(cls.records, FakeEncoder())
        cls.task = evaluation_tasks_v5()[0]
        cls.contracts = json.loads((ROOT / "data" / "stage7_task_claim_contracts.json").read_text(encoding="utf-8"))

    def test_bm25_dense_hybrid_stable_top5(self):
        question = self.task["question"]
        for method in (self.retriever.bm25, self.retriever.dense, self.retriever.hybrid):
            first = method(question); second = method(question)
            self.assertEqual([r["source_id"] for r in first], [r["source_id"] for r in second]); self.assertEqual(len(first), 5)

    def test_query_api_accepts_question_only(self):
        ids = [r["source_id"] for r in self.retriever.bm25(self.task["question"])]
        self.assertEqual(ids, [r["source_id"] for r in self.retriever.bm25(self.task["question"])])

    def test_ranking_metrics(self):
        result = ranking_metrics(["a", "b", "c"], {"b"})
        self.assertEqual(result["recall_at_5"], 1); self.assertEqual(result["mrr_at_5"], .5)

    def test_choice_and_citation_layers(self):
        context = self.retriever.bm25(self.task["question"])[0]; unit = context["evidence_units"][0]
        answer = {"selected_option": self.task["correct_option"], "answer_value": self.task["correct_option"], "confidence_percent": 90,
                  "needs_review": False, "citations": [{"source_id": context["source_id"], "evidence_unit_id": unit["evidence_unit_id"], "claim_ids": unit["supported_claim_ids"], "supports": "answer_value"}]}
        ev = evaluate_answer_v5(self.task, answer, structure_passed=True, retrieved_source_ids=[context["source_id"]],
            provided_units={unit["evidence_unit_id"]: unit}, all_source_ids={r["source_id"] for r in self.records},
            all_units=self.units, all_claim_ids={c for r in self.records for c in r["claim_ids"]}, contract=self.contracts[self.task["task_id"]])
        self.assertTrue(ev.answer_choice_passed); self.assertTrue(ev.citation_claim_supported_by_unit)

    def test_confidence_metrics(self):
        rows = [{"automatic_decision_made": True, "confidence_percent": 80, "answer_choice_passed": True},
                {"automatic_decision_made": True, "confidence_percent": 80, "answer_choice_passed": False}]
        self.assertAlmostEqual(brier_score(rows), .34); self.assertAlmostEqual(expected_calibration_error(rows), .3)

    def test_paired_statistics(self):
        a = [False, False, True, True]; b = [True, False, True, False]
        self.assertEqual(mcnemar_exact(a, b)["p_value"], 1.0)
        self.assertIn("ci_low", paired_bootstrap_accuracy(a, b, samples=200))


class Stage7EventTests(unittest.TestCase):
    def test_hash_chain_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            append_event(path, experiment_id="e", task_id="t", variant="v", from_state=None, to_state="planned", payload={"a": 1})
            append_event(path, experiment_id="e", task_id="t", variant="v", from_state="planned", to_state="logged")
            events = load_events(path); self.assertEqual(verify_chain(events), [])
            events[0]["to_state"] = "tampered"; self.assertTrue(verify_chain(events))

    def test_terminal_resume_key(self):
        events = [{"experiment_id": "e", "task_id": "t", "variant": "v", "to_state": "request_outcome_unknown"}]
        self.assertIn(("e", "t", "v"), terminal_keys(events))


class Stage7FakeIntegrationTests(unittest.TestCase):
    def test_exactly_sixty_planned_calls_and_fake_execution(self):
        records, unit_map = load_stage7_corpus(); retriever = Stage7Retriever(records, FakeEncoder())
        tasks = {task["task_id"]: task for task in evaluation_tasks_v5()}; by_source = {row["source_id"]: row for row in records}
        calls = []
        def caller(settings, request, schema):
            calls.append((request.task_id, request.variant)); task = tasks[request.task_id]; citations = []
            if request.variant != "baseline_v5":
                source = by_source[request.allowed_source_ids[0]]; unit = source["evidence_units"][0]
                citations = [{"source_id": source["source_id"], "evidence_unit_id": unit["evidence_unit_id"], "claim_ids": unit["supported_claim_ids"], "supports": "answer_value"}]
            answer = {"task_id": request.task_id, "selected_option": task["correct_option"], "answer_value": task["correct_option"],
                      "short_answer": task["correct_option"], "explanation_summary": "fake integration", "knowledge_points": [task["topic"]],
                      "confidence_percent": 80, "needs_review": False, "citations": citations, "tool_evidence_ids": []}
            result = CallResult("success", json.dumps(answer), 10, 5, 15, 2, None, None, None)
            telemetry = CodexExecutionTelemetry(True, 1, 1, 2, 2, 20, 0, 2, None, "success", True)
            return Stage6CodexOutcome(result, telemetry)
        settings = LLMSettings(None, None, None, None, "responses", "prompt", 60, None, None)
        with tempfile.TemporaryDirectory() as directory:
            event_path = Path(directory) / "events.jsonl"; raw_path = Path(directory) / "runs.jsonl"
            with patch.object(stage7_experiment, "EVENT_PATH", event_path), patch.object(stage7_experiment, "RAW_RUN_PATH", raw_path), patch.object(stage7_experiment, "validate_manifest", return_value=[]):
                result = stage7_experiment.execute(settings, retriever, caller=caller)
                again = stage7_experiment.execute(settings, retriever, caller=caller)
            self.assertEqual(len(result), 60); self.assertEqual(len(again), 60); self.assertEqual(len(calls), 60)
            self.assertEqual(Counter(v for _, v in calls), Counter(baseline_v5=20, bm25_v5=20, hybrid_v5=20))
            self.assertEqual([x.position for x in stage7_experiment.build_plan()], list(range(1, 61)))
            self.assertEqual(verify_chain(load_events(event_path)), [])

    def test_exploratory_call_requires_ack_and_calls_once(self):
        records, _ = load_stage7_corpus(); retriever = Stage7Retriever(records, FakeEncoder())
        task = evaluation_tasks_v5()[0]; calls = []
        def caller(settings, request, schema):
            calls.append(request.task_id)
            source = next(row for row in records if row["source_id"] == request.allowed_source_ids[0]) if request.allowed_source_ids else None
            citations = [] if source is None else [{"source_id": source["source_id"], "evidence_unit_id": source["evidence_units"][0]["evidence_unit_id"], "claim_ids": source["evidence_units"][0]["supported_claim_ids"], "supports": "answer_value"}]
            answer = {"task_id": task["task_id"], "selected_option": task["correct_option"], "answer_value": task["correct_option"], "short_answer": task["correct_option"], "explanation_summary": "fake", "knowledge_points": [task["topic"]], "confidence_percent": 80, "needs_review": False, "citations": citations, "tool_evidence_ids": []}
            return Stage6CodexOutcome(CallResult("success", json.dumps(answer), 1, 1, 2, 1, None, None, None), CodexExecutionTelemetry(True, 1, 1, 1, 1, 1, 0, 1, None, "success", True))
        settings = LLMSettings(None, None, None, None, "responses", "prompt", 60, None, None)
        self.assertNotIn("correct_option", preview_exploratory(task, "baseline_v5", retriever)["task"])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError): execute_exploratory(settings, task, "baseline_v5", retriever, acknowledged=False, caller=caller, log_path=Path(directory) / "x.jsonl")
            result = execute_exploratory(settings, task, "baseline_v5", retriever, acknowledged=True, caller=caller, log_path=Path(directory) / "x.jsonl")
        self.assertEqual(result["call_status"], "success"); self.assertEqual(calls, [task["task_id"]])


if __name__ == "__main__": unittest.main()

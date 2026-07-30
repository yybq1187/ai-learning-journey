"""阶段三真实实验的子集、dry-run、恢复和假客户端全流程测试。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_api import CallResult  # noqa: E402
from settings import LLMSettings  # noqa: E402
from stage3_experiment import build_items, dry_run, execute, load_experiment_tasks  # noqa: E402


def _settings() -> LLMSettings:
    return LLMSettings(None, None, "gpt-5.6-terra", "test", "responses", "prompt", 60, None, None)


def _fake_adapter(settings, request, schema):
    payload = {
        "task_id": request.task_id,
        "final_answer": "需要复核",
        "solution_outline": ["假客户端只验证全流程。"],
        "knowledge_points": ["离线测试"],
        "confidence": "low",
        "needs_review": True,
        "citations": ([{"source_id": request.allowed_source_ids[0], "claim": "测试引用"}] if request.variant == "retrieval" else []),
    }
    raw = json.dumps(payload, ensure_ascii=False)
    return CallResult("success", raw, 100, 20, 120, 5, "fake", None, None)


class Stage3ExperimentTests(unittest.TestCase):
    def test_locked_subset_is_balanced_and_excludes_holdout(self) -> None:
        tasks = load_experiment_tasks()
        self.assertEqual(len(tasks), 20)
        self.assertEqual(sum(task["task_type"] == "deterministic" for task in tasks), 10)
        self.assertEqual(sum(task["task_type"] == "concept" for task in tasks), 5)
        self.assertEqual(sum(task["task_type"] == "explanation" for task in tasks), 5)
        self.assertTrue(all(task["split"] != "holdout" for task in tasks))

    def test_dry_run_does_not_initialize_cli_or_network(self) -> None:
        items = build_items(load_experiment_tasks())
        with patch("subprocess.run", side_effect=AssertionError("dry-run called subprocess")), patch(
            "socket.socket", side_effect=AssertionError("dry-run opened network")
        ):
            summary = dry_run(items, _settings(), "stage3-test")
        self.assertEqual(summary["planned_call_count"], 40)
        self.assertEqual(len(summary["items"]), 40)

    def test_fake_client_completes_forty_items_and_resume_skips_them(self) -> None:
        items = build_items(load_experiment_tasks())
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "run.jsonl"
            first = execute(items, _settings(), "stage3-test", log_path, resume=False, limit=None, adapter=_fake_adapter)
            second = execute(items, _settings(), "stage3-test", log_path, resume=True, limit=None, adapter=_fake_adapter)
            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(first["executed_in_this_process"], 40)
        self.assertEqual(second["executed_in_this_process"], 0)
        self.assertEqual(len(rows), 40)
        self.assertTrue(all("raw_response" in row for row in rows))


if __name__ == "__main__":
    unittest.main()

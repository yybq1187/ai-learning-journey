"""用假客户端运行 10×2 全流程，确认不联网也能验收配对实验编排。"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from experiment_reporting import build_public_experiment_report, write_public_reports  # noqa: E402
from run_experiment import build_experiment_items, execute_items  # noqa: E402
from run_logging import load_run_records  # noqa: E402
from settings import load_settings  # noqa: E402
from task_data import DEFAULT_DATA_PATH, load_and_validate_tasks  # noqa: E402


class DynamicFakeResponses:
    """根据提示词中的任务 ID 构造契约正确答案，不包含任何网络行为。"""

    def __init__(self, tasks: dict[str, dict]) -> None:
        self.tasks = tasks
        self.call_count = 0

    def create(self, **kwargs):
        self.call_count += 1
        user_prompt = kwargs["input"]
        task_match = re.search(r'"task_id":\s*"([^"]+)"', user_prompt)
        if task_match is None:
            raise AssertionError("假客户端没有在提示词中找到 task_id。")
        task = self.tasks[task_match.group(1)]
        evaluation = task["evaluation"]
        citations = []
        source_ids = re.findall(r'"source_id":\s*"([^"]+)"', user_prompt)
        if source_ids:
            citations = [{"source_id": source_ids[0], "claim": "本地固定资料支持该规则。"}]
        payload = {
            "task_id": task["id"],
            "final_answer": evaluation["reference_answer"],
            "solution_outline": ["按题目对应规则完成计算或说明。"],
            "knowledge_points": evaluation["required_keywords"] or ["基础数学规则"],
            "confidence": "medium",
            "needs_review": evaluation["answer_kind"] == "keyword_rubric",
            "citations": citations,
        }
        return SimpleNamespace(
            output_text=json.dumps(payload, ensure_ascii=False),
            usage=SimpleNamespace(input_tokens=100, output_tokens=50, total_tokens=150),
            _request_id=f"fake-{self.call_count}",
        )


class PairedExperimentTests(unittest.TestCase):
    def test_fake_client_completes_twenty_items_and_public_report(self) -> None:
        task_records = load_and_validate_tasks(DEFAULT_DATA_PATH).records
        tasks = {task["id"]: task for task in task_records}
        items = build_experiment_items(task_records, "paired")
        self.assertEqual(len(items), 20)
        self.assertEqual(
            [(item.record["id"], item.variant) for item in items[:2]],
            [("s2-task-001", "baseline"), ("s2-task-001", "retrieval")],
        )
        endpoint = DynamicFakeResponses(tasks)
        client = SimpleNamespace(responses=endpoint)
        settings = load_settings(environ={
            "MATH_LLM_API_KEY": "test-key",
            "MATH_LLM_MODEL": "fake-model",
            "MATH_LLM_PROVIDER_LABEL": "offline-fake-client",
        })
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            log_path = directory_path / "fake-paired.jsonl"
            result = execute_items(
                items,
                settings,
                "fake-paired",
                log_path,
                resume=False,
                retry_failed=False,
                limit=None,
                client=client,
            )
            raw_records = load_run_records(log_path)
            public_records, summary = build_public_experiment_report(
                "fake-paired", log_path, require_complete=True
            )
            write_public_reports(
                public_records,
                summary,
                directory_path / "results.jsonl",
                directory_path / "summary.json",
                directory_path / "report.md",
            )
            self.assertTrue((directory_path / "report.md").is_file())
        self.assertEqual(result["executed_in_this_process"], 20)
        self.assertEqual(endpoint.call_count, 20)
        self.assertEqual(len(raw_records), 20)
        self.assertEqual(len(public_records), 20)
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["variants"]["baseline"]["call_success"]["rate"], 1.0)
        self.assertEqual(summary["variants"]["retrieval"]["citation_present"]["rate"], 1.0)

    def test_formal_report_pauses_when_any_planned_item_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            empty_log = Path(directory) / "empty.jsonl"
            empty_log.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "缺少 20"):
                build_public_experiment_report("incomplete", empty_log, require_complete=True)


if __name__ == "__main__":
    unittest.main()

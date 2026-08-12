"""测试阶段四公开结果脱敏与结果后诊断边界。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stage4_posthoc_format_diagnostic import extract_candidate  # noqa: E402
from stage4_public_reporting import sanitize_public_records  # noqa: E402
from stage4_workflow import load_fixed_evaluation_tasks  # noqa: E402


class StageFourPublicReportingTests(unittest.TestCase):
    def test_public_error_is_replaced_without_changing_error_type(self) -> None:
        rows = [{
            "error_type": "CodexCliError",
            "sanitized_error": "failed at C:/Users/example/private/file.json",
        }]
        safe = sanitize_public_records(rows)
        serialized = json.dumps(safe, ensure_ascii=False)
        self.assertEqual(safe[0]["error_type"], "CodexCliError")
        self.assertNotIn("C:/Users", serialized)
        self.assertIn("本地忽略日志", serialized)

    def test_posthoc_extraction_is_limited_to_deterministic_formats(self) -> None:
        tasks = {task["id"]: task for task in load_fixed_evaluation_tasks()}
        self.assertEqual(extract_candidate(tasks["s3-linear-algebra-10"], "内积为 1。"), "1")
        self.assertEqual(extract_candidate(tasks["s3-probability-10"], "点数大于 4 的概率是 1/3。"), "1/3")
        self.assertEqual(extract_candidate(tasks["s3-statistics-10"], "加权平均数为 7/2，即 3.5。"), "3.5")
        symbolic = extract_candidate(tasks["s3-calculus-10"], "当 x>0 时，f'(x)=1/(2√x)。")
        self.assertIn("sqrt(x)", symbolic or "")
        self.assertIsNone(extract_candidate(tasks["s3-statistics-11"], "长期覆盖率约为95%。"))


if __name__ == "__main__":
    unittest.main()

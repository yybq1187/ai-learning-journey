"""检验提示词版本、渲染结果、指纹和参考答案隔离。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from prompting import load_prompt_template, render_prompt  # noqa: E402
from task_data import DEFAULT_DATA_PATH, load_and_validate_tasks  # noqa: E402


class PromptingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.record = load_and_validate_tasks(DEFAULT_DATA_PATH).records[0]
        cls.template = load_prompt_template()

    def test_prompt_renders_schema_and_task_input(self) -> None:
        rendered = render_prompt(self.record, self.template)
        self.assertEqual(rendered.version, "math_answer_v1")
        self.assertIn('"final_answer"', rendered.system_prompt)
        self.assertIn(self.record["id"], rendered.user_prompt)
        self.assertIn(self.record["question"], rendered.user_prompt)
        self.assertNotIn("{{OUTPUT_SCHEMA}}", rendered.system_prompt)
        self.assertNotIn("{{TASK_INPUT}}", rendered.user_prompt)

    def test_prompt_never_contains_evaluation_answer(self) -> None:
        rendered = render_prompt(self.record, self.template)
        combined = rendered.system_prompt + rendered.user_prompt
        self.assertNotIn("reference_answer", combined)
        self.assertNotIn(self.record["evaluation"]["reference_answer"], combined)

    def test_same_content_has_stable_fingerprint(self) -> None:
        first = render_prompt(self.record, self.template)
        second = render_prompt(self.record, self.template)
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(len(first.fingerprint), 16)

    def test_path_like_prompt_version_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_prompt_template("../outside")

    def test_retrieval_prompt_requires_context_and_contains_only_public_context(self) -> None:
        template = load_prompt_template("math_answer_rag_v1")
        with self.assertRaisesRegex(ValueError, "contexts"):
            render_prompt(self.record, template)
        contexts = [{
            "source_id": "source-001",
            "title": "示例资料",
            "score": 1.2,
            "snippet": "示例片段",
            "text_zh": "公开中文片段",
            "text_en": "public English text",
            "source_title": "Example",
        }]
        rendered = render_prompt(self.record, template, contexts=contexts)
        self.assertEqual(rendered.version, "math_answer_rag_v1")
        self.assertIn("source-001", rendered.user_prompt)
        self.assertNotIn("reference_answer", rendered.user_prompt)
        self.assertNotIn(self.record["evaluation"]["reference_answer"], rendered.user_prompt)


if __name__ == "__main__":
    unittest.main()

"""检验第三方语料字段、分文件许可边界和固定规模。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from corpus import DEFAULT_CORPUS_PATHS, load_and_validate_corpus  # noqa: E402


class CorpusTests(unittest.TestCase):
    def test_fixed_corpus_is_valid_balanced_and_license_separated(self) -> None:
        result = load_and_validate_corpus()
        self.assertEqual(result.errors, [])
        self.assertEqual(len(result.records), 10)
        self.assertEqual(Counter(record["topic"] for record in result.records), {
            "algebra": 2,
            "calculus": 2,
            "linear_algebra": 2,
            "probability": 2,
            "statistics": 2,
        })
        self.assertEqual({record["license"] for record in result.records}, {
            "CC BY-NC-SA 4.0", "CC BY-SA 3.0"
        })

    def test_wrong_license_in_file_is_rejected(self) -> None:
        openstax_text = DEFAULT_CORPUS_PATHS[0].read_text(encoding="utf-8")
        changed = openstax_text.replace("CC BY-NC-SA 4.0", "CC BY-SA 3.0", 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "openstax_chunks.jsonl"
            path.write_text(changed, encoding="utf-8")
            result = load_and_validate_corpus((path,))
        self.assertTrue(any("统一使用" in error for error in result.errors))


if __name__ == "__main__":
    unittest.main()

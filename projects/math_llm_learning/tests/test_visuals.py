"""检验三张公开图表可以从脱敏报告生成。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from generate_visuals import generate_visuals  # noqa: E402


def metric(numerator: int, denominator: int) -> dict[str, float | int]:
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator}


class VisualTests(unittest.TestCase):
    def test_three_png_files_are_generated_from_public_contract(self) -> None:
        variant = {
            "structure_pass": metric(9, 10),
            "automatic_answer_pass": metric(8, 10),
            "keyword_coverage": metric(9, 10),
            "citation_id_valid": metric(10, 10),
            "tokens": {"total": 1000},
            "latency_ms": {"total": 2000},
        }
        summary = {
            "public_record_count": 2,
            "variants": {"baseline": variant, "retrieval": variant},
        }
        records = [
            {"evaluation": {"error_types": []}},
            {"evaluation": {"error_types": ["citation_missing"]}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            paths = generate_visuals(summary, records, Path(directory))
            self.assertEqual(len(paths), 3)
            self.assertTrue(all(path.is_file() and path.stat().st_size > 1000 for path in paths))


if __name__ == "__main__":
    unittest.main()

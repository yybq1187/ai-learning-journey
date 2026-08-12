"""运行人工标注的离线回归集并生成公开校准报告。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evaluation_v2 import evaluate_payload_v2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE = PROJECT_ROOT / "data" / "fixtures" / "evaluation_v2_regression.jsonl"
DEFAULT_JSON_REPORT = PROJECT_ROOT / "reports" / "evaluation_v2_calibration.json"
DEFAULT_MARKDOWN_REPORT = PROJECT_ROOT / "reports" / "evaluation_v2_calibration.md"


def load_cases(path: Path = DEFAULT_FIXTURE) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_task(case: dict[str, Any]) -> dict[str, Any]:
    """把紧凑回归样例转换成评测器使用的任务契约。"""
    return {
        "verification": {
            "method": case["method"],
            "reference_answer": case["reference"],
            "allowed_equivalent_forms": [],
            "concept_groups": case.get("concept_groups", []),
            "allowed_symbols": case.get("allowed_symbols", []),
            "tolerance": case.get("tolerance", "0"),
        }
    }


def run_calibration(path: Path = DEFAULT_FIXTURE) -> dict[str, Any]:
    """逐例比较实际状态与预先保存的期望结论。"""
    details: list[dict[str, Any]] = []
    for case in load_cases(path):
        payload = {
            "final_answer": case["candidate"],
            "solution_outline": [],
            "knowledge_points": [],
            "confidence": "high",
            "needs_review": False,
            "citations": [],
        }
        result = evaluate_payload_v2(build_task(case), payload, structure_passed=True)
        passed = (
            result.automatic_status == case["expected_status"]
            and result.surface_status == case["expected_surface"]
        )
        details.append({
            "case_id": case["case_id"],
            "description": case["description"],
            "method": case["method"],
            "expected_status": case["expected_status"],
            "actual_status": result.automatic_status,
            "expected_surface": case["expected_surface"],
            "actual_surface": result.surface_status,
            "passed": passed,
            "evidence": result.evidence,
            "error_types": result.error_types,
        })
    passed_count = sum(item["passed"] for item in details)
    return {
        "title": "阶段三评测器 v2 离线校准",
        "fixture_origin": "全部样例由人工编写；运行过程没有调用任何模型或网络接口。",
        "case_count": len(details),
        "passed_count": passed_count,
        "consistency": passed_count / len(details) if details else None,
        "acceptance_threshold": 0.95,
        "acceptance_passed": bool(details) and passed_count / len(details) >= 0.95,
        "details": details,
        "scope_note": "回归集验证评测程序的已声明行为，不代表任何真实模型的数学表现。",
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 阶段三评测器 v2 离线校准",
        "",
        "我用人工编写的正例、反例和安全边界样例检查评测器；本次运行没有调用模型，也不代表真实模型表现。",
        "",
        f"- 样例：{report['passed_count']}/{report['case_count']} 通过",
        f"- 一致率：{report['consistency']:.1%}",
        f"- 验收阈值：{report['acceptance_threshold']:.0%}",
        f"- 是否达到阈值：{'是' if report['acceptance_passed'] else '否'}",
        "",
        "| 样例 | 方法 | 期望/实际状态 | 期望/实际表面分类 | 结果 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in report["details"]:
        lines.append(
            f"| {item['case_id']} | {item['method']} | {item['expected_status']} / {item['actual_status']} | "
            f"{item['expected_surface']} / {item['actual_surface']} | {'通过' if item['passed'] else '冲突'} |"
        )
    lines.extend(["", "评测器只覆盖有限规则。超出白名单的符号表达式、无法安全解析的数值和所有解释/证明题会进入复核，不自动声称数学正确。", ""])
    return "\n".join(lines)


def write_reports(report: dict[str, Any]) -> None:
    DEFAULT_JSON_REPORT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_JSON_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    DEFAULT_MARKDOWN_REPORT.write_text(render_markdown(report), encoding="utf-8", newline="\n")


def main() -> int:
    report = run_calibration()
    write_reports(report)
    print(json.dumps({key: report[key] for key in ("case_count", "passed_count", "consistency", "acceptance_passed")}, ensure_ascii=False, indent=2))
    return 0 if report["acceptance_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

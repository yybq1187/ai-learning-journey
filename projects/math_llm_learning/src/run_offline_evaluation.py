"""用人工编写的响应回归样例检查自动评测与错误分类。

这个脚本不调用任何模型。它只证明给定固定输入时，评测程序能稳定产生预期证据，
不能用来描述任何真实模型的准确率、解释质量或引用质量。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from evaluation import ERROR_TYPES, evaluate_response
from structured_output import parse_structured_answer
from task_data import DEFAULT_DATA_PATH, load_and_validate_tasks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE_PATH = PROJECT_ROOT / "data" / "fixtures" / "evaluation_cases.jsonl"
DEFAULT_JSON_REPORT_PATH = PROJECT_ROOT / "reports" / "offline_evaluation_report.json"
DEFAULT_MARKDOWN_REPORT_PATH = PROJECT_ROOT / "reports" / "offline_evaluation_report.md"


def load_cases(path: Path) -> list[dict[str, Any]]:
    """读取评测回归样例，并检查固定字段与错误枚举。"""
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    required = {
        "case_id", "task_id", "variant", "allowed_source_ids", "call_status", "raw_response", "expected"
    }
    for line_number, case in enumerate(cases, start=1):
        if not isinstance(case, dict) or set(case) != required:
            raise ValueError(f"评测样例第 {line_number} 行字段不符合约定。")
        unknown_errors = set(case["expected"]["error_types"]) - ERROR_TYPES
        if unknown_errors:
            raise ValueError(f"评测样例第 {line_number} 行包含未知错误类型：{sorted(unknown_errors)}")
    return cases


def run_offline_evaluation(
    task_path: Path = DEFAULT_DATA_PATH,
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
) -> dict[str, Any]:
    """运行全部人工样例，并返回逐例证据和稳定汇总。"""
    validation = load_and_validate_tasks(task_path)
    if validation.errors:
        raise ValueError("任务数据未通过校验：" + "；".join(validation.errors))
    tasks = {record["id"]: record for record in validation.records}
    details: list[dict[str, Any]] = []
    for case in load_cases(fixture_path):
        task = tasks.get(case["task_id"])
        if task is None:
            raise ValueError(f"离线样例引用了未知任务：{case['task_id']}")
        parsed = None
        if case["call_status"] == "success":
            parsed = parse_structured_answer(
                case["raw_response"],
                expected_task_id=case["task_id"],
                allowed_source_ids=case["allowed_source_ids"],
            )
        result = evaluate_response(
            task=task,
            call_status=case["call_status"],
            parsed=parsed,
            variant=case["variant"],
            allowed_source_ids=case["allowed_source_ids"],
        ).to_dict()
        expected = case["expected"]
        observed = {key: result[key] for key in expected}
        details.append({
            "case_id": case["case_id"],
            "task_id": case["task_id"],
            "variant": case["variant"],
            "expected": expected,
            "observed": observed,
            "expectation_matched": observed == expected,
            "matched_keywords": result["matched_keywords"],
            "missing_keywords": result["missing_keywords"],
            "citation_id_valid": result["citation_id_valid"],
            "citation_present": result["citation_present"],
            "scope_note": result["scope_note"],
        })
    return {
        "title": "离线评测回归报告",
        "scope_note": "全部响应样例均由人工编写；没有调用模型；只验证评测程序，不代表真实模型表现。",
        "manual_review_performed": False,
        "case_count": len(details),
        "expectation_matched_count": sum(item["expectation_matched"] for item in details),
        "error_type_counts": dict(sorted(Counter(
            error for item in details for error in item["observed"]["error_types"]
        ).items())),
        "cases": details,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """把 JSON 汇总渲染为便于公开阅读的中文报告。"""
    lines = [
        "# 离线评测回归报告",
        "",
        "这份报告中的回答样例全部由我人工编写，没有调用任何模型。它只验证评测程序的确定性行为，不代表真实模型表现。",
        "",
        f"- 回归样例：{report['case_count']} 条",
        f"- 符合预期：{report['expectation_matched_count']} 条",
        "- 人工解释质量复核：未进行",
        "",
        "## 覆盖范围",
        "",
        "| 样例 | 任务 | 变体 | 结构通过 | 自动答案通过 | 错误类型 | 与预期一致 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in report["cases"]:
        observed = item["observed"]
        errors = ", ".join(observed["error_types"]) or "无"
        lines.append(
            f"| {item['case_id']} | {item['task_id']} | {item['variant']} | "
            f"{observed['structure_passed']} | {observed['answer_passed']} | {errors} | "
            f"{item['expectation_matched']} |"
        )
    lines.extend([
        "",
        "## 解释边界",
        "",
        "精确题只执行 Unicode NFKC、大小写和空白规范化，不判断代数等价。解释题只统计 `final_answer`、`solution_outline` 和 `knowledge_points` 中的关键词覆盖。关键词齐全不代表解释完整或证明严谨，引用 ID 存在也不代表资料真正支持对应结论。",
        "",
    ])
    return "\n".join(lines)


def write_reports(report: dict[str, Any], json_path: Path, markdown_path: Path) -> None:
    """保存公开 JSON 与 Markdown 报告。"""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_markdown(report), encoding="utf-8", newline="\n")


def main() -> int:
    """运行离线评测，并在任一样例偏离预期时返回非零退出码。"""
    parser = argparse.ArgumentParser(description="运行阶段二自动评测离线回归。")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURE_PATH)
    parser.add_argument("--json-report", type=Path, default=DEFAULT_JSON_REPORT_PATH)
    parser.add_argument("--markdown-report", type=Path, default=DEFAULT_MARKDOWN_REPORT_PATH)
    args = parser.parse_args()
    report = run_offline_evaluation(args.tasks, args.fixtures)
    write_reports(report, args.json_report, args.markdown_report)
    print(f"离线评测回归：{report['expectation_matched_count']}/{report['case_count']} 个样例符合预期。")
    print("样例由人工编写，没有调用模型，不代表真实模型表现。")
    return 0 if report["expectation_matched_count"] == report["case_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

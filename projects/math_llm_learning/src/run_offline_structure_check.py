"""用人工编写的离线响应检查提示词渲染和结构化解析流程。

这里没有调用任何大模型。离线样例只用于证明成功与失败分支能够按预期工作，
不能被解释为模型准确率、模型能力或真实调用结果。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from prompting import DEFAULT_PROMPT_VERSION, load_prompt_template, render_prompt
from structured_output import parse_structured_answer
from task_data import DEFAULT_DATA_PATH, load_and_validate_tasks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE_PATH = PROJECT_ROOT / "data" / "fixtures" / "structured_output_cases.jsonl"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "offline_structure_check.json"
DEFAULT_PREVIEW_PATH = PROJECT_ROOT / "reports" / "prompt_preview.md"


def load_fixture_cases(path: Path) -> list[dict[str, Any]]:
    """读取离线回归样例，并检查最小字段集合。"""
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    required = {"case_id", "task_id", "expected_valid", "raw_response"}
    for index, case in enumerate(cases, start=1):
        if not isinstance(case, dict) or set(case) != required:
            raise ValueError(f"离线样例第 {index} 行字段不符合约定。")
        if not isinstance(case["expected_valid"], bool):
            raise ValueError(f"离线样例第 {index} 行 expected_valid 必须是布尔值。")
    return cases


def run_checks(
    task_path: Path = DEFAULT_DATA_PATH,
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> tuple[dict[str, Any], str]:
    """渲染提示词、解析全部离线响应，并返回报告和首条提示词预览。"""
    validation = load_and_validate_tasks(task_path)
    if validation.errors:
        raise ValueError("任务数据未通过校验：" + "；".join(validation.errors))
    records_by_id = {record["id"]: record for record in validation.records}
    template = load_prompt_template(prompt_version)
    cases = load_fixture_cases(fixture_path)
    details: list[dict[str, Any]] = []
    fingerprints: dict[str, str] = {}

    for case in cases:
        task_id = case["task_id"]
        if task_id not in records_by_id:
            raise ValueError(f"离线样例引用了未知任务：{task_id}")
        rendered = render_prompt(records_by_id[task_id], template)
        fingerprints[task_id] = rendered.fingerprint
        parsed = parse_structured_answer(case["raw_response"], task_id)
        observed_valid = parsed.passed
        details.append({
            "case_id": case["case_id"],
            "task_id": task_id,
            "expected_valid": case["expected_valid"],
            "observed_valid": observed_valid,
            "expectation_matched": observed_valid == case["expected_valid"],
            "errors": parsed.errors,
        })

    matched_count = sum(item["expectation_matched"] for item in details)
    report = {
        "scope_note": "人工编写的离线结构回归样例；没有调用模型，不代表模型表现。",
        "prompt_version": template.version,
        "case_count": len(details),
        "expectation_matched_count": matched_count,
        "valid_case_count": sum(item["observed_valid"] for item in details),
        "invalid_case_count": sum(not item["observed_valid"] for item in details),
        "error_message_counts": dict(sorted(Counter(error for item in details for error in item["errors"]).items())),
        "prompt_fingerprints": fingerprints,
        "cases": details,
    }
    first_task = validation.records[0]
    preview = render_prompt(first_task, template)
    preview_text = "\n".join([
        "# 提示词预览",
        "",
        "这份预览只展示提示词与第一条任务输入，不包含参考答案，也没有发起模型调用。",
        "",
        f"- 版本：`{preview.version}`",
        f"- 内容指纹：`{preview.fingerprint}`",
        "",
        "## System",
        "",
        "```text",
        preview.system_prompt,
        "```",
        "",
        "## User",
        "",
        "```text",
        preview.user_prompt,
        "```",
        "",
    ])
    return report, preview_text


def write_outputs(report: dict[str, Any], preview: str, report_path: Path, preview_path: Path) -> None:
    """保存离线检查报告和不含答案的提示词预览。"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.write_text(preview, encoding="utf-8", newline="\n")


def main() -> int:
    """运行离线结构检查；任何预期不匹配都会返回非零退出码。"""
    parser = argparse.ArgumentParser(description="运行阶段二提示词与结构化输出离线检查。")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURE_PATH)
    parser.add_argument("--prompt-version", default=DEFAULT_PROMPT_VERSION)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--preview", type=Path, default=DEFAULT_PREVIEW_PATH)
    args = parser.parse_args()
    report, preview = run_checks(args.tasks, args.fixtures, args.prompt_version)
    write_outputs(report, preview, args.report, args.preview)
    print(f"离线结构检查：{report['expectation_matched_count']}/{report['case_count']} 个样例符合预期。")
    print("没有发起模型调用；这些结果只验证本地提示词和解析代码。")
    return 0 if report["expectation_matched_count"] == report["case_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

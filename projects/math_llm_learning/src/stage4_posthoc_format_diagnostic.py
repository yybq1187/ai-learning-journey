"""对阶段四确定性短答案执行结果后格式诊断。

这个诊断是在查看真实回答后增加的，因此不能替换冻结主评测。它只回答一个较窄的
问题：若从短答案末尾提取有限数值，或把常见根式/分式记号改写成受限解析器支持的
形式，候选结果是否与参考答案及工具结果等价。
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

from evaluation_v2 import evaluate_payload_v2
from stage4_experiment import DEFAULT_PUBLIC_RESULTS
from stage4_workflow import load_fixed_evaluation_tasks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON_REPORT = PROJECT_ROOT / "reports" / "stage4_posthoc_format_diagnostic.json"
DEFAULT_MARKDOWN_REPORT = PROJECT_ROOT / "reports" / "stage4_posthoc_format_diagnostic.md"
NUMBER_TOKEN = re.compile(r"[+-]?(?:\d+/[+-]?\d+|\d+\.\d+|\d+)")


def _rewrite_latex_fraction(text: str) -> str:
    """只改写一层简单分式；嵌套或未知 LaTeX 不进入自动解析。"""
    pattern = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
    previous = None
    current = text
    while current != previous:
        previous = current
        current = pattern.sub(r"(\1)/(\2)", current)
    return current


def extract_candidate(task: dict[str, Any], short_answer: str) -> str | None:
    """按冻结任务声明的方法执行有限、可解释的格式提取。"""
    method = task["verification"]["method"]
    text = unicodedata.normalize("NFKC", short_answer).strip()
    if method == "numeric":
        tokens = NUMBER_TOKEN.findall(text)
        return tokens[-1] if tokens else None
    if method == "symbolic":
        text = re.sub(r"\\sqrt\{([A-Za-z])\}", r"sqrt(\1)", text)
        text = re.sub(r"√\s*([A-Za-z])", r"sqrt(\1)", text)
        text = _rewrite_latex_fraction(text)
        text = text.replace("\\,", "").replace("\\", "")
        return text
    if method == "exact":
        return text
    return None


def _evaluate_candidate(task: dict[str, Any], candidate: str) -> dict[str, Any]:
    payload = {
        "final_answer": candidate,
        "solution_outline": [candidate],
        "knowledge_points": ["格式诊断"],
        "confidence": "low",
        "needs_review": False,
        "citations": [],
    }
    result = evaluate_payload_v2(task, payload, structure_passed=True, variant="baseline")
    return result.to_dict()


def build_diagnostic(results_path: Path = DEFAULT_PUBLIC_RESULTS) -> dict[str, Any]:
    tasks = {task["id"]: task for task in load_fixed_evaluation_tasks()}
    rows = [
        json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    details: list[dict[str, Any]] = []
    for row in rows:
        if row["task_type"] != "deterministic":
            continue
        task = tasks[row["task_id"]]
        payload = row.get("parsed_response")
        short_answer = payload.get("short_answer") if isinstance(payload, dict) else None
        if row["call_status"] != "success" or not isinstance(short_answer, str):
            details.append({
                "task_id": row["task_id"], "variant": row["variant"],
                "status": "call_or_structure_failure", "original_short_answer": None,
                "extracted_candidate": None, "posthoc_equivalent": None,
                "tool_posthoc_consistent": None,
            })
            continue
        candidate = extract_candidate(task, short_answer)
        evaluated = _evaluate_candidate(task, candidate) if candidate else None
        equivalent = bool(evaluated and evaluated["answer_passed"] is True)
        tool_consistent: bool | None = None
        if row["variant"] == "retrieval_tool_v2" and row.get("tool_evidence"):
            tool_task = deepcopy(task)
            tool_task["verification"]["reference_answer"] = str(row["tool_evidence"]["result_value"])
            tool_consistent = bool(candidate and _evaluate_candidate(tool_task, candidate)["answer_passed"] is True)
        frozen_pass = row["evaluation"].get("short_answer_passed") is True
        status = (
            "frozen_passed" if frozen_pass else
            "posthoc_equivalent_after_format_extraction" if equivalent else
            "still_not_auto_checkable"
        )
        details.append({
            "task_id": row["task_id"],
            "variant": row["variant"],
            "status": status,
            "original_short_answer": short_answer,
            "extracted_candidate": candidate,
            "posthoc_equivalent": equivalent,
            "tool_posthoc_consistent": tool_consistent,
        })
    variants: dict[str, Any] = {}
    for variant in ("baseline_v2", "retrieval_v2", "retrieval_tool_v2"):
        subset = [item for item in details if item["variant"] == variant]
        available = [item for item in subset if item["posthoc_equivalent"] is not None]
        tool = [item for item in subset if item["tool_posthoc_consistent"] is not None]
        variants[variant] = {
            "planned_deterministic_count": len(subset),
            "call_or_structure_failure_count": sum(item["status"] == "call_or_structure_failure" for item in subset),
            "posthoc_equivalent": {
                "numerator": sum(item["posthoc_equivalent"] is True for item in available),
                "denominator": len(available),
            },
            "tool_posthoc_consistent": {
                "numerator": sum(item["tool_posthoc_consistent"] is True for item in tool),
                "denominator": len(tool),
            },
            "status_counts": dict(sorted(Counter(item["status"] for item in subset).items())),
        }
    return {
        "title": "阶段四确定性短答案的结果后格式诊断",
        "created_after_result_inspection": True,
        "replaces_frozen_primary_metrics": False,
        "scope": "只处理 15 个确定性实验项的有限数值、平方根和简单分式格式。",
        "variants": variants,
        "details": details,
        "limitations": [
            "规则是在查看真实回答后增加，不能作为预注册或冻结主评测。",
            "只检查结果等价，不审查 explanation 的数学严谨性。",
            "没有将概念题同义表达扩展纳入诊断，避免结果后扩大关键词 rubric。",
            "这一诊断不改变原始日志、冻结评测值或高置信度失败计数。",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 阶段四确定性短答案的结果后格式诊断",
        "",
        "我在查看真实响应后发现，冻结解析器无法处理部分带中文前缀、定义域说明、Unicode 根号或附带小数的正确短答案。因此我增加了一个单独的离线诊断，但不修改冻结主指标。",
        "",
        "- 是否在查看结果后建立：是",
        "- 是否替换冻结主指标：否",
        f"- 范围：{report['scope']}",
        "",
        "| 变体 | 有响应的确定性项 | 格式提取后等价 | 工具结果等价 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for variant, stats in report["variants"].items():
        equivalent = stats["posthoc_equivalent"]
        tool = stats["tool_posthoc_consistent"]
        tool_text = "不适用" if tool["denominator"] == 0 else f"{tool['numerator']}/{tool['denominator']}"
        lines.append(
            f"| `{variant}` | {equivalent['denominator']} | "
            f"{equivalent['numerator']}/{equivalent['denominator']} | {tool_text} |"
        )
    lines.extend([
        "", "## 逐项诊断", "",
        "| 任务 | 变体 | 原短答案 | 提取候选 | 状态 |",
        "| --- | --- | --- | --- | --- |",
    ])
    for item in report["details"]:
        original = str(item["original_short_answer"] or "—").replace("|", "\\|")
        candidate = str(item["extracted_candidate"] or "—").replace("|", "\\|")
        lines.append(f"| `{item['task_id']}` | `{item['variant']}` | {original} | `{candidate}` | {item['status']} |")
    lines.extend(["", "## 限制", ""])
    lines.extend(f"- {item}" for item in report["limitations"])
    lines.append("")
    return "\n".join(lines)


def write_reports(report: dict[str, Any]) -> None:
    DEFAULT_JSON_REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    DEFAULT_MARKDOWN_REPORT.write_text(render_markdown(report), encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="生成阶段四结果后格式诊断。")
    parser.add_argument("--results", type=Path, default=DEFAULT_PUBLIC_RESULTS)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = build_diagnostic(args.results)
    if args.write:
        write_reports(report)
    print(json.dumps(report["variants"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

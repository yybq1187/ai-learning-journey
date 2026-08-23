"""构造并运行阶段六人工离线评测回归集。

这些样例由本地代码显式列举，没有调用模型或网络。它们只验证评测程序的有限
规范化、拒绝和 abstention 行为，不代表任何真实模型表现。
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

from evaluation_v4 import evaluate_typed_answer_v4
from task_data_v4 import PROJECT_ROOT, load_and_validate_tasks_v4


FIXTURE_PATH = PROJECT_ROOT / "data" / "fixtures" / "evaluation_v4_regression.jsonl"
JSON_REPORT = PROJECT_ROOT / "reports" / "stage6_evaluator_v4_regression.json"
MARKDOWN_REPORT = PROJECT_ROOT / "reports" / "stage6_evaluator_v4_regression.md"


def _payload(task: dict[str, Any], answer: str, confidence: str = "medium") -> dict[str, Any]:
    return {
        "task_id": task["task_id"], "answer_type": task["answer_type"],
        "answer_value": answer, "short_answer": answer, "explanation": answer,
        "knowledge_points": ["人工回归"], "confidence": confidence,
        "needs_review": False, "citations": [], "tool_evidence_ids": [],
    }


def build_cases() -> list[dict[str, Any]]:
    loaded = load_and_validate_tasks_v4()
    if loaded.errors:
        raise ValueError("阶段六任务未通过校验。")
    tasks = loaded.records
    eval_tasks = [task for task in tasks if task["split"] == "protocol_sealed_evaluation"]
    by = {(task["topic"], task["task_type"]): task for task in eval_tasks}
    cases: list[dict[str, Any]] = []

    def add(category: str, task: dict[str, Any], answer: str, expected: str, *, structure: bool = True) -> None:
        cases.append({
            "case_id": f"s6-reg-{len(cases) + 1:03d}", "category": category,
            "task": copy.deepcopy(task), "payload": _payload(task, answer),
            "structure_passed": structure, "expected_status": expected,
        })

    numeric = by[("statistics", "deterministic")]
    for answer in ("3.5", "7/2", "3.50", "+3.5", "03.500", "14/4", "3.5000", "解为3.5", "结果为7/2", "答案:3.5"):
        add("cross_representation", numeric, answer, "passed")
    for answer in ("3.5001", "3", "4", "8/2", "-3.5"):
        add("numeric_mismatch", numeric, answer, "failed")
    for answer in ("1/0", "NaN", "Infinity", "__import__('os')", "三点五"):
        add("numeric_rejected", numeric, answer, "needs_review")

    equation = by[("algebra", "deterministic")]
    for answer in ("x=3", "x = 3", "3", "解为3", "解为 x＝3。", "答案:x=3", "+3", "03", "x=6/2", "结果为3"):
        add("equation_surface", equation, answer, "passed")
    for answer in ("x=2", "4", "x=-3", "x=7/2", "x=0"):
        add("equation_mismatch", equation, answer, "failed")
    for answer in ("x属于实数", "x=3或4", "任意实数", "x.__class__", ""):
        add("equation_rejected", equation, answer, "needs_review")

    symbolic = by[("calculus", "deterministic")]
    for answer in ("6x^5", "6*x**5", "x^5*6", "3x^5+3x^5", "12*x**5/2", "6 x ^ 5", "6×x^5", "6*x*x*x*x*x", "答案:6x^5", "6*(x^5)"):
        add("symbolic_equivalent", symbolic, answer, "passed")
    for answer in ("5x^6", "6x^4", "x^5", "6+x^5", "-6x^5"):
        add("symbolic_mismatch", symbolic, answer, "failed")
    for answer in ("x.__class__", "open('x')", "sin(y)", "[x]", "x/0"):
        add("symbolic_rejected", symbolic, answer, "needs_review")

    boolean_task = copy.deepcopy(equation)
    boolean_task.update({
        "task_id": "s6-reg-boolean", "task_type": "deterministic", "answer_type": "boolean",
        "comparison_domain": "boolean", "numeric_equivalence_policy": "boolean",
        "reference_value": "是", "allowed_variables": [],
    })
    for answer in ("true", "YES", "是", "成立", "正确"):
        add("boolean_true", boolean_task, answer, "passed")
    for answer in ("false", "否", "不成立"):
        add("boolean_false", boolean_task, answer, "failed")
    for answer in ("大概是", "是，因为显然"):
        add("boolean_rejected", boolean_task, answer, "needs_review")

    for topic in ("algebra", "calculus", "linear_algebra", "probability", "statistics"):
        task = by[(topic, "concept")]
        grammar = loaded.grammars[task["concept_grammar_id"]]
        first = [concept["accepted_forms"][0] for concept in grammar["required_concepts"]]
        second = [concept["accepted_forms"][min(1, len(concept["accepted_forms"]) - 1)] for concept in grammar["required_concepts"]]
        forbidden = grammar["forbidden_claims"][0]["forms"][0]
        add("concept_all_required", task, "；".join(first), "passed")
        add("concept_synonyms", task, "；".join(second), "passed")
        add("concept_partial", task, first[0], "needs_review")
        add("concept_forbidden", task, "；".join([*first, forbidden]), "failed")
        add("concept_empty", task, "未给出概念说明", "needs_review")
        explanation = copy.deepcopy(task)
        explanation["task_type"] = "explanation"
        add("explanation_review", explanation, "；".join(first), "needs_review")

    for index in range(5):
        add("structure_failure", equation, f"x={index}", "not_checked", structure=False)
    for answer in ("1e999999", "--3.5", "3//2", "{7:2}", "3.5;import os"):
        add("security_numeric", numeric, answer, "needs_review")
    for variable in ("y", "z", "t", "result", "answer"):
        add("unknown_variable", equation, f"{variable}=3", "failed")
    for topic in ("algebra", "calculus", "linear_algebra", "probability", "statistics"):
        task = by[(topic, "concept")]
        grammar = loaded.grammars[task["concept_grammar_id"]]
        form = grammar["required_concepts"][0]["accepted_forms"][0]
        add("negated_concept", task, f"并非{form}", "needs_review")
    if len(cases) != 120:
        raise AssertionError(f"回归集必须恰好为 120 条，实际为 {len(cases)}。")
    return cases


def run_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    loaded = load_and_validate_tasks_v4()
    rows: list[dict[str, Any]] = []
    for case in cases:
        result = evaluate_typed_answer_v4(
            case["task"], case["payload"], structure_passed=case["structure_passed"],
            grammars=loaded.grammars,
        )
        rows.append({
            "case_id": case["case_id"], "category": case["category"],
            "expected_status": case["expected_status"], "actual_status": result.automatic_status,
            "matched": case["expected_status"] == result.automatic_status,
        })
    return {
        "title": "阶段六评测器 v4 人工离线回归",
        "scope": "样例由人工编写；没有调用模型；只用于评测程序回归；不代表真实模型表现。",
        "case_count": len(rows), "matched_count": sum(row["matched"] for row in rows),
        "model_calls": 0, "categories": dict(Counter(row["category"] for row in rows)),
        "rows": rows,
    }


def write_artifacts(cases: list[dict[str, Any]], report: dict[str, Any]) -> None:
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(
        "".join(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n" for case in cases),
        encoding="utf-8", newline="\n",
    )
    JSON_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    lines = [
        "# 阶段六评测器 v4 人工离线回归", "", report["scope"], "",
        f"- 样例数：{report['case_count']}；",
        f"- 与预期一致：{report['matched_count']}/{report['case_count']}；",
        "- 模型调用：0。", "", "## 分类数量", "",
    ]
    lines.extend(f"- `{name}`：{count}；" for name, count in sorted(report["categories"].items()))
    MARKDOWN_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    cases = build_cases()
    report = run_cases(cases)
    write_artifacts(cases, report)
    print(f"阶段六离线回归：{report['matched_count']}/{report['case_count']}。")
    return 0 if report["matched_count"] == report["case_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""生成并运行阶段五人工离线评测回归集。

这些样例只组合预先写明的候选短答案，没有调用模型。它们的用途是锁定格式规范化、
数值/符号边界和概念组行为，不能被解释为真实模型表现。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from evaluation_v3 import automatic_decision_coverage, evaluate_typed_answer_v3
from task_data_v3 import PROJECT_ROOT, load_and_validate_tasks


FIXTURE_PATH = PROJECT_ROOT / "data" / "fixtures" / "evaluation_v3_regression.jsonl"
REPORT_JSON = PROJECT_ROOT / "reports" / "stage5_evaluator_v3_regression.json"
REPORT_MD = PROJECT_ROOT / "reports" / "stage5_evaluator_v3_regression.md"


def _payload(task: dict[str, Any], answer: str, confidence: str = "medium", review: bool = False) -> dict[str, Any]:
    return {
        "task_id": task["task_id"],
        "answer_type": task["answer_type"],
        "answer_value": answer,
        "short_answer": answer,
        "explanation": answer,
        "knowledge_points": ["离线回归"],
        "confidence": confidence,
        "needs_review": review,
        "citations": [],
        "tool_evidence_ids": [],
    }


def _boolean_task() -> dict[str, Any]:
    return {
        "task_id": "s5-fixture-boolean",
        "answer_type": "boolean",
        "reference_value": "true",
        "absolute_tolerance": "0",
        "allowed_variables": [],
        "evaluation_method": "boolean_finite_set",
        "concept_groups": [],
    }


def build_cases() -> list[dict[str, Any]]:
    validation = load_and_validate_tasks()
    if validation.errors:
        raise ValueError("任务数据未通过校验：" + "；".join(validation.errors))
    by_type: dict[str, dict[str, Any]] = {}
    for task in validation.records:
        by_type.setdefault(task["answer_type"], task)
    tasks = {
        "equation_solution": by_type["equation_solution"],
        "symbolic_expression": by_type["symbolic_expression"],
        "rational": by_type["rational"],
        "decimal": by_type["decimal"],
        "concept": next(task for task in validation.records if task["answer_type"] == "concept"),
        "boolean": _boolean_task(),
    }
    specs: list[tuple[str, str, str, str, bool, bool]] = []

    def add(kind: str, values: list[tuple[str, str, str]]) -> None:
        for answer, expected, note in values:
            specs.append((kind, answer, expected, note, True, False))

    add("equation_solution", [
        ("x=3", "passed", "精确方程形式"), ("x = 3", "passed", "冗余空白"),
        ("3", "passed", "省略变量"), ("解为 3", "passed", "中文前缀"),
        ("x＝3。", "passed", "全角等号和终止标点"), ("答案：x=3", "passed", "答案前缀"),
        ("x=4", "failed", "数值错误"), ("y=3", "failed", "未知变量"),
        ("x=3=3", "needs_review", "多个等号"), ("x=三", "needs_review", "不支持中文数字"),
        ("x=NaN", "needs_review", "非有限数"), ("", "not_checked", "空答案由结构层拦截"),
    ])
    add("symbolic_expression", [
        ("3*x**2", "passed", "精确表达式"), ("3x^2", "passed", "隐式乘法与乘方"),
        ("3*x*x", "passed", "代数等价"), ("f'(x)=3x²", "passed", "导数前缀与上标"),
        ("x^2*3", "passed", "交换顺序"), ("3*x^2。", "passed", "终止标点"),
        ("2*x", "failed", "符号不等价"), ("y^2", "needs_review", "未知变量"),
        ("x.__class__", "needs_review", "属性访问"), ("unknown(x)", "needs_review", "未知函数"),
        ("1/(x-x)", "needs_review", "除零"), ("x^" + "2" * 130, "needs_review", "超长表达式"),
    ])
    add("rational", [
        ("-2", "passed", "整数"), ("-2/1", "passed", "分数约分"),
        ("-4/2", "passed", "可约分分数"), ("-2.0", "passed", "有限小数"),
        (" -2。", "passed", "空白和标点"), ("-6/3", "passed", "另一个等价分数"),
        ("2", "failed", "符号错误"), ("-3/2", "failed", "数值错误"),
        ("1/0", "needs_review", "零分母"), ("NaN", "needs_review", "NaN"),
        ("Infinity", "needs_review", "Infinity"), ("1+1", "needs_review", "不执行算术字符串"),
    ])
    add("decimal", [
        ("3", "passed", "整数十进制"), ("3.0", "passed", "尾随零"),
        ("3.00", "passed", "多个尾随零"), ("6/2", "passed", "分数与小数等价"),
        (" 3。", "passed", "空白和标点"), ("30/10", "passed", "可约分分数"),
        ("3.1", "failed", "零容差下不等"), ("2.999", "failed", "近似值不等"),
        ("1/0", "needs_review", "零分母"), ("NaN", "needs_review", "NaN"),
        ("Infinity", "needs_review", "Infinity"), ("三", "needs_review", "不支持中文数字"),
    ])
    add("boolean", [
        ("true", "passed", "英文真值"), ("TRUE", "passed", "大小写"),
        ("yes", "passed", "英文肯定"), ("是。", "passed", "中文肯定与标点"),
        ("成立", "passed", "中文成立"), ("false", "failed", "英文假值"),
        ("不成立", "failed", "中文假值"), ("可能", "needs_review", "有限集合之外"),
    ])

    concept_task = tasks["concept"]
    forms = [group["accepted_forms"][0] for group in concept_task["concept_groups"]]
    all_forms = "；".join(forms)
    concept_values = [
        (all_forms, "passed", "全部概念组"),
        (" ".join(forms), "passed", "空格分隔概念组"),
        (all_forms + "。", "passed", "终止标点"),
        (concept_task["reference_value"], "passed", "参考表述"),
        (forms[0], "failed", "只覆盖首个概念组"),
        ("无关表述", "failed", "全部缺失"),
        ("", "not_checked", "空答案由结构层拦截"),
        (all_forms, "passed", "高置信度正确"),
        (forms[0], "failed", "高置信度错误"),
        (all_forms, "passed", "模型主动要求复核"),
        (all_forms.replace("零", "0"), "failed", "未登记替换不猜测"),
        ("判别式" + all_forms, "passed", "额外说明不影响覆盖"),
    ]
    add("concept", concept_values)

    cases: list[dict[str, Any]] = []
    for index, (kind, answer, expected, note, structure, _) in enumerate(specs, start=1):
        task = tasks[kind]
        effective_structure = structure and answer != ""
        confidence = "high" if note == "高置信度错误" else "medium"
        review = note == "模型主动要求复核"
        cases.append({
            "case_id": f"v3-reg-{index:03d}",
            "category": kind,
            "note": note,
            "task": task,
            "payload": _payload(task, answer, confidence, review),
            "structure_passed": effective_structure,
            "expected_status": expected,
        })
    if len(cases) < 60:
        raise AssertionError("离线评测回归集不能少于 60 条。")
    return cases


def write_cases(cases: list[dict[str, Any]]) -> None:
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(
        "".join(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n" for case in cases),
        encoding="utf-8",
        newline="\n",
    )


def run_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for case in cases:
        evaluation = evaluate_typed_answer_v3(
            case["task"], case["payload"], structure_passed=case["structure_passed"]
        ).to_dict()
        results.append({
            "case_id": case["case_id"],
            "category": case["category"],
            "note": case["note"],
            "expected_status": case["expected_status"],
            "actual_status": evaluation["automatic_status"],
            "matched_expectation": case["expected_status"] == evaluation["automatic_status"],
            "evaluation": evaluation,
        })
    summary = {
        "title": "阶段五评测器 v3 人工离线回归",
        "sample_origin": "样例由人工编写",
        "model_calls": 0,
        "scope": "只用于评测程序回归，不代表真实模型表现",
        "case_count": len(results),
        "matched_count": sum(result["matched_expectation"] for result in results),
        "status_counts": dict(sorted(Counter(result["actual_status"] for result in results).items())),
        "category_counts": dict(sorted(Counter(result["category"] for result in results).items())),
        "automatic_decision_coverage": automatic_decision_coverage(
            result["evaluation"] for result in results
        ),
        "results": results,
    }
    return summary


def write_reports(summary: dict[str, Any]) -> None:
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    coverage = summary["automatic_decision_coverage"]
    markdown = f"""# 阶段五评测器 v3 人工离线回归

我用这组固定样例锁定类型化答案评测器的有限行为。

- 样例由人工编写；
- 没有调用模型；
- 只用于评测程序回归，不代表真实模型表现；
- 样例数：{summary['case_count']}；
- 与预期一致：{summary['matched_count']}/{summary['case_count']}；
- 自动决策覆盖率：{coverage['numerator']}/{coverage['denominator']}（{coverage['ratio']:.1%}）。

## 覆盖范围

这组样例覆盖分数约分、小数与分数等价、中文前缀、终止标点、全角符号、错误变量、
未知函数、除零、非有限数、超长/恶意表达式、布尔有限集合、概念组完整与缺失、
高置信度错误和模型主动要求复核。符号表达超出白名单时只标记需要复核，不执行代码。

## 边界

概念组通过只表示预定义表达被覆盖，不能证明解释完整或数学推理严谨。正式实验会继续把
`explanation_review_status` 固定为 `not_manually_reviewed`。
"""
    REPORT_MD.write_text(markdown, encoding="utf-8", newline="\n")


def main() -> int:
    cases = build_cases()
    write_cases(cases)
    summary = run_cases(cases)
    write_reports(summary)
    if summary["matched_count"] != summary["case_count"]:
        mismatches = [result["case_id"] for result in summary["results"] if not result["matched_expectation"]]
        raise AssertionError("离线回归出现不一致：" + "、".join(mismatches))
    print(f"阶段五评测器 v3 离线回归通过：{summary['matched_count']}/{summary['case_count']}。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

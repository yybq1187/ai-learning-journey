"""用阶段五 v3 评测器只读回放阶段四公开回答。"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from evaluation_v3 import automatic_decision_coverage, evaluate_typed_answer_v3
from stage5_prompting import PROJECT_ROOT
from task_data_v2 import load_and_validate_tasks


STAGE4_RESULTS = PROJECT_ROOT / "reports" / "stage4_fixed_results.jsonl"
OUTPUT_JSON = PROJECT_ROOT / "reports" / "stage4_v3_replay.json"
OUTPUT_MD = PROJECT_ROOT / "reports" / "stage4_v3_replay.md"


def _v3_task(task: dict[str, Any]) -> dict[str, Any]:
    verification = task["verification"]
    if task["task_type"] != "deterministic":
        answer_type = "concept"
    else:
        answer_type = {
            "algebra": "equation_solution", "calculus": "symbolic_expression",
            "linear_algebra": "rational", "probability": "rational", "statistics": "decimal",
        }[task["topic"]]
    groups = [
        {"group_id": group["group_id"], "accepted_forms": group["alternatives"]}
        for group in verification.get("concept_groups", [])
    ]
    return {
        "task_id": task["id"], "answer_type": answer_type,
        "reference_value": verification["reference_answer"],
        "absolute_tolerance": str(verification.get("tolerance", "0")),
        "allowed_variables": verification.get("allowed_symbols", ["x"] if answer_type in {"equation_solution", "symbolic_expression"} else []),
        "evaluation_method": answer_type if answer_type != "concept" else "predefined_concept_coverage",
        "concept_groups": groups,
    }


def build_replay() -> dict[str, Any]:
    validation = load_and_validate_tasks()
    if validation.errors:
        raise ValueError("阶段四任务来源未通过校验：" + "；".join(validation.errors))
    task_map = {task["id"]: task for task in validation.records if task["split"] == "holdout"}
    rows = [json.loads(line) for line in STAGE4_RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    results: list[dict[str, Any]] = []
    for row in rows:
        task = _v3_task(task_map[row["task_id"]])
        old_payload = row.get("parsed_response") or {}
        payload = {
            "answer_value": old_payload.get("short_answer", ""),
            "short_answer": old_payload.get("short_answer", ""),
            "explanation": old_payload.get("explanation", ""),
            "knowledge_points": old_payload.get("knowledge_points", []),
            "confidence": old_payload.get("confidence"),
            "needs_review": old_payload.get("needs_review", False),
        }
        replay = evaluate_typed_answer_v3(
            task, payload, structure_passed=row["evaluation"].get("structure_passed") is True
        ).to_dict()
        results.append({
            "task_id": row["task_id"], "variant": row["variant"],
            "v2_frozen_short_answer_passed": row["evaluation"].get("short_answer_passed"),
            "v3_replay_automatic_status": replay["automatic_status"],
            "v3_replay_typed_answer_passed": replay["typed_answer_passed"],
            "v3_replay_automatic_decision_made": replay["automatic_decision_made"],
            "v3_replay_verification_method": replay["verification_method"],
        })
    structured = [result for result in results if result["v3_replay_automatic_status"] != "not_checked"]
    coverage = automatic_decision_coverage([
        {"structure_passed": True, "automatic_decision_made": result["v3_replay_automatic_decision_made"]}
        for result in structured
    ])
    return {
        "title": "阶段四公开回答的评测器 v3 只读回放",
        "created_after_result_inspection": True,
        "replaces_frozen_metrics": False,
        "model_calls": 0,
        "raw_logs_read": False,
        "record_count": len(results),
        "v2_frozen_pass_count": sum(result["v2_frozen_short_answer_passed"] is True for result in results),
        "v3_replay_pass_count": sum(result["v3_replay_typed_answer_passed"] is True for result in results),
        "v3_automatic_decision_coverage": coverage,
        "v3_status_counts": dict(sorted(Counter(result["v3_replay_automatic_status"] for result in results).items())),
        "stage4_frozen_tool_consistency": {"numerator": 1, "denominator": 5},
        "scope_note": "评测器 v3 在查看阶段四结果后开发，本报告不能替代阶段四冻结主指标。",
        "results": results,
    }


def main() -> int:
    report = build_replay()
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    coverage = report["v3_automatic_decision_coverage"]
    text = f"""# 阶段四公开回答的评测器 v3 只读回放

评测器 v3 在查看阶段四结果后开发。本报告只读取阶段四公开回答，没有模型调用、没有
读取原始日志，也不修改阶段四 JSONL、汇总、报告或图表。

- 阶段四公开记录：{report['record_count']}；
- v2 冻结短答案通过：{report['v2_frozen_pass_count']}/{report['record_count']}；
- v3 回放通过：{report['v3_replay_pass_count']}/{report['record_count']}；
- v3 自动决策覆盖：{coverage['numerator']}/{coverage['denominator']}；
- 阶段四冻结工具一致性仍为 1/5。

`created_after_result_inspection=true`，`replaces_frozen_metrics=false`。回放只能说明新规则
如何读取旧的公开短答案，不能替代阶段四冻结主指标。
"""
    OUTPUT_MD.write_text(text, encoding="utf-8", newline="\n")
    print(json.dumps({
        "record_count": report["record_count"],
        "v3_replay_pass_count": report["v3_replay_pass_count"],
        "coverage": coverage,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

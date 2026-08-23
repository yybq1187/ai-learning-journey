"""用阶段六统一数学值只读回放阶段五公开工具回答。

这个诊断在阶段五结果已经可见之后开发，只读取阶段五公开脱敏结果，不读取原始日志，
不发起模型调用，也不修改阶段五任何文件。它不能替代阶段五冻结工具一致性 8/10。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evaluation_v4 import canonicalize_equation, canonicalize_numeric
from symbolic_verification import check_symbolic_equivalence
from task_data_v4 import PROJECT_ROOT


STAGE5_RESULTS = PROJECT_ROOT / "reports" / "stage5_robust_results.jsonl"
STAGE5_SUMMARY = PROJECT_ROOT / "reports" / "stage5_robust_summary.json"
OUTPUT_JSON = PROJECT_ROOT / "reports" / "stage5_v4_replay.json"
OUTPUT_MD = PROJECT_ROOT / "reports" / "stage5_v4_replay.md"


def _equivalent(row: dict[str, Any]) -> tuple[bool | None, str, bool]:
    response = row.get("parsed_response") or {}
    answer = str(response.get("answer_value", ""))
    tool = str((row.get("tool_evidence") or {}).get("result_value", ""))
    answer_type = row["answer_type"]
    if answer_type in {"rational", "decimal"}:
        left, left_kind = canonicalize_numeric(answer, answer_type)
        right, right_kind = canonicalize_numeric(tool, answer_type)
        if left.status != "parsed" or right.status != "parsed":
            return None, "v4_numeric_parse_rejected", False
        return left.exact_fraction == right.exact_fraction, "v4_exact_fraction_bridge", left_kind != right_kind
    if answer_type == "equation_solution":
        left = canonicalize_equation(answer, ["x"])
        right = canonicalize_equation(tool, ["x"])
        if left.status != "parsed" or right.status != "parsed":
            return None, "v4_equation_parse_rejected", False
        return left.exact_fraction == right.exact_fraction, "v4_equation_exact", False
    if answer_type == "symbolic_expression":
        check = check_symbolic_equivalence(answer, tool, allowed_symbols=["x"], timeout_ms=250)
        if check.status not in {"equivalent", "not_equivalent"}:
            return None, f"v4_symbolic_{check.status}", False
        return check.status == "equivalent", "v4_restricted_sympy", False
    return None, "v4_unsupported_replay_type", False


def build_replay() -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in STAGE5_RESULTS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = json.loads(STAGE5_SUMMARY.read_text(encoding="utf-8"))
    tool_rows = [row for row in rows if row["variant"] == "retrieval_tool_v3"]
    details: list[dict[str, Any]] = []
    for row in tool_rows:
        replay, method, bridge = _equivalent(row)
        details.append({
            "task_id": row["task_id"],
            "topic": row["topic"],
            "answer_type": row["answer_type"],
            "frozen_tool_answer_consistent": row["evaluation"].get("tool_answer_consistent"),
            "v4_replay_tool_answer_consistent": replay,
            "verification_method": method,
            "cross_representation_bridge_used": bridge,
        })
    frozen = summary["variants"]["retrieval_tool_v3"]["tool_answer_consistent"]
    decided = [row for row in details if row["v4_replay_tool_answer_consistent"] is not None]
    return {
        "title": "阶段五公开工具回答的 v4 只读回放",
        "created_after_stage5_result_inspection": True,
        "replaces_stage5_frozen_metrics": False,
        "model_calls": 0,
        "reads_raw_logs": False,
        "modifies_stage5_artifacts": False,
        "scope": "只重放阶段五 10 个 retrieval-tool 公开回答，检查统一数学值能否处理 Fraction/Decimal 跨表示。",
        "stage5_frozen_tool_consistency": frozen,
        "v4_replay_tool_consistency": {
            "numerator": sum(row["v4_replay_tool_answer_consistent"] is True for row in decided),
            "denominator": len(decided),
            "ratio": sum(row["v4_replay_tool_answer_consistent"] is True for row in decided) / len(decided) if decided else 0.0,
        },
        "bridge_used_count": sum(row["cross_representation_bridge_used"] for row in details),
        "details": details,
    }


def main() -> int:
    report = build_replay()
    OUTPUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    frozen = report["stage5_frozen_tool_consistency"]
    replay = report["v4_replay_tool_consistency"]
    text = f"""# 阶段五公开工具回答的 v4 只读回放

这个回放在阶段五结果已经可见之后创建：

```json
{{
  "created_after_stage5_result_inspection": true,
  "replaces_stage5_frozen_metrics": false
}}
```

我只读取阶段五公开脱敏结果，没有读取原始日志，没有模型调用，也没有修改阶段五文件。
阶段五冻结工具一致性仍为 {frozen['numerator']}/{frozen['denominator']}，不能被覆盖。

使用阶段六统一数学值重新检查后，可自动决定的工具回答一致性为
{replay['numerator']}/{replay['denominator']}，其中有 {report['bridge_used_count']} 项实际使用
Fraction/Decimal 跨表示桥梁。这个数值只说明 v4 对已知历史格式问题的只读诊断能力，
不能作为阶段五预注册指标。
"""
    OUTPUT_MD.write_text(text, encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""阶段五结果后有限格式诊断；不修改或替代冻结主指标。"""

from __future__ import annotations

import json
from fractions import Fraction
from typing import Any

from stage5_experiment import DEFAULT_PUBLIC_RESULTS
from task_data_v3 import PROJECT_ROOT


OUTPUT_JSON = PROJECT_ROOT / "reports" / "stage5_posthoc_format_diagnostic.json"
OUTPUT_MD = PROJECT_ROOT / "reports" / "stage5_posthoc_format_diagnostic.md"


def _fraction(value: str) -> Fraction | None:
    try:
        return Fraction(value.strip())
    except (ValueError, ZeroDivisionError):
        return None


def build_diagnostic() -> dict[str, Any]:
    rows = [json.loads(line) for line in DEFAULT_PUBLIC_RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    tool_rows = [row for row in rows if row["variant"] == "retrieval_tool_v3"]
    details: list[dict[str, Any]] = []
    for row in tool_rows:
        frozen = row["evaluation"].get("tool_answer_consistent")
        diagnostic = frozen
        method = "frozen_result_unchanged"
        if frozen is not True and row["answer_type"] == "decimal":
            answer = _fraction(str((row.get("parsed_response") or {}).get("answer_value", "")))
            tool_value = _fraction(str((row.get("tool_evidence") or {}).get("result_value", "")))
            diagnostic = answer is not None and tool_value is not None and answer == tool_value
            method = "posthoc_exact_fraction_decimal_bridge"
        details.append({
            "task_id": row["task_id"],
            "frozen_tool_answer_consistent": frozen,
            "posthoc_limited_format_consistent": diagnostic,
            "diagnostic_method": method,
        })
    return {
        "title": "阶段五工具一致性结果后有限格式诊断",
        "created_after_result_inspection": True,
        "replaces_frozen_metrics": False,
        "scope": "只为 decimal answer_value 与工具精确分数之间增加 Fraction 等价桥梁，不重评概念题或解释。",
        "frozen_metric": {
            "numerator": sum(row["frozen_tool_answer_consistent"] is True for row in details),
            "denominator": len(details),
        },
        "posthoc_diagnostic": {
            "numerator": sum(row["posthoc_limited_format_consistent"] is True for row in details),
            "denominator": len(details),
        },
        "details": details,
    }


def main() -> int:
    report = build_diagnostic()
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    frozen = report["frozen_metric"]
    diagnostic = report["posthoc_diagnostic"]
    text = f"""# 阶段五工具一致性结果后有限格式诊断

这个诊断在查看正式结果后创建，`created_after_result_inspection=true`，并且
`replaces_frozen_metrics=false`。冻结主指标仍是 {frozen['numerator']}/{frozen['denominator']}。

我只检查两个 `decimal` 任务中“模型十进制 `3.5`”与“工具精确分数 `7/2`”是否可由
`Fraction` 判定为同一个数。有限格式诊断为 {diagnostic['numerator']}/{diagnostic['denominator']}。
这说明冻结 8/10 主要暴露了工具参考格式桥梁缺失，不能用结果后诊断覆盖原指标。
"""
    OUTPUT_MD.write_text(text, encoding="utf-8", newline="\n")
    print(json.dumps({"frozen": frozen, "posthoc": diagnostic}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

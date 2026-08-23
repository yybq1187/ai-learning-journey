"""阶段六离线界面的安全数据读取与展示投影。

这个模块刻意不导入 ``stage6_experiment``，也不提供模型调用函数。这样，离线
Streamlit 页面和 Notebook 在导入时不会接触真实执行入口、``.env`` 或本地原始
日志。阶段六正式实验尚未获得授权时，这条边界也可以由测试直接验证。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from task_data_v4 import (
    PROJECT_ROOT,
    load_and_validate_tasks_v4,
    select_split_v4,
    to_model_input_v4,
)


REPORTS_DIR = PROJECT_ROOT / "reports"
OFFLINE_PLAN = REPORTS_DIR / "stage6_offline_plan.json"
REGRESSION_REPORT = REPORTS_DIR / "stage6_evaluator_v4_regression.json"
RETRIEVAL_REPORT = REPORTS_DIR / "stage6_retrieval_pre_freeze.json"
PUBLIC_RESULTS = REPORTS_DIR / "stage6_results.jsonl"
PUBLIC_SUMMARY = REPORTS_DIR / "stage6_summary.json"

PRIVATE_KEYS = {
    "reference_value", "comparison_domain", "numeric_equivalence_policy",
    "absolute_tolerance", "concept_grammar_id", "expected_source_ids",
    "expected_evidence_unit_ids", "tool_contract", "robustness_pair_id",
    "pair_role", "request_id", "raw_response", "stdout", "stderr",
}


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def safe_for_display(value: Any) -> Any:
    """递归移除本地评测字段和执行层敏感字段。"""

    if isinstance(value, dict):
        return {
            key: safe_for_display(item)
            for key, item in value.items()
            if key not in PRIVATE_KEYS
        }
    if isinstance(value, list):
        return [safe_for_display(item) for item in value]
    return value


def load_stage6_public_state(
    *,
    offline_plan_path: Path = OFFLINE_PLAN,
    regression_path: Path = REGRESSION_REPORT,
    retrieval_path: Path = RETRIEVAL_REPORT,
    results_path: Path = PUBLIC_RESULTS,
    summary_path: Path = PUBLIC_SUMMARY,
) -> dict[str, Any]:
    """读取阶段六可公开文件；缺少正式结果时返回清晰的空状态。"""

    loaded = load_and_validate_tasks_v4()
    if loaded.errors:
        raise ValueError("阶段六任务数据未通过校验。")
    evaluation_tasks = select_split_v4(loaded.records, "protocol_sealed_evaluation")
    return {
        "tasks": [to_model_input_v4(task) for task in evaluation_tasks],
        "offline_plan": _read_json(offline_plan_path),
        "regression": _read_json(regression_path),
        "retrieval": _read_json(retrieval_path),
        "records": safe_for_display(_read_jsonl(results_path)),
        "summary": safe_for_display(_read_json(summary_path)),
        "real_experiment_available": results_path.is_file() and summary_path.is_file(),
    }


def build_task_preview(task_id: str) -> dict[str, Any]:
    """返回模型可见任务投影，不暴露参考值、语法或工具参数。"""

    state = load_stage6_public_state()
    for task in state["tasks"]:
        if task["task_id"] == task_id:
            return task
    raise ValueError(f"未知阶段六正式任务：{task_id}。")

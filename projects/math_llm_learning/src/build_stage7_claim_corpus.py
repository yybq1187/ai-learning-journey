"""为阶段七任务建立项目自编的 claim—evidence 事实卡。

每张卡片与一条外部任务的知识点对应，但不复制上游 cot_content。卡片明确属于
项目自编材料，不沿用阶段四至六的 OpenStax/Hefferon 历史片段。
"""

from __future__ import annotations

import json
from pathlib import Path

from task_data_v5 import PROJECT_ROOT, load_tasks_v5, validate_tasks_v5


SOURCE_PATH = PROJECT_ROOT / "data" / "stage7_claim_sources.jsonl"
UNIT_PATH = PROJECT_ROOT / "data" / "stage7_evidence_units.jsonl"
CONTRACT_PATH = PROJECT_ROOT / "data" / "stage7_task_claim_contracts.json"

TOPIC_NAMES = {
    "algebra": ("代数", "algebra"), "calculus": ("微积分与分析", "calculus and analysis"),
    "linear_algebra": ("线性代数", "linear algebra"), "probability": ("概率", "probability"),
    "statistics": ("统计", "statistics"),
}


def _choice_text(task: dict) -> str:
    return task["options"][ord(task["correct_option"]) - 65]


def build() -> tuple[list[dict], list[dict], dict[str, dict]]:
    tasks = load_tasks_v5()
    errors = validate_tasks_v5(tasks)
    if errors:
        raise ValueError("；".join(errors))
    sources: list[dict] = []
    units: list[dict] = []
    contracts: dict[str, dict] = {}
    for task in tasks:
        source_id = f"s7-fact-{task['upstream_id']}"
        claim_id = f"s7-claim-{task['upstream_id']}"
        unit_ids = [f"{source_id}#u1", f"{source_id}#u2"]
        zh, en = TOPIC_NAMES[task["topic"]]
        correct_text = _choice_text(task)
        sources.append({
            "source_id": source_id, "topic": task["topic"],
            "title_zh": f"{zh}事实卡：{task['upstream_id']}",
            "title_en": f"{en.title()} fact card: {task['upstream_id']}",
            "summary_zh": f"我为外部任务 {task['upstream_id']} 整理的短事实卡，用于检索与引用链实验。",
            "summary_en": f"A short project-authored fact card for external task {task['upstream_id']}.",
            "claim_ids": [claim_id], "source_kind": "project_authored_math_fact",
            "design_note": "根据公开题面和标准选项整理；不包含上游 cot_content，也不代表独立人工证明审阅。",
        })
        units.extend([
            {
                "evidence_unit_id": unit_ids[0], "source_id": source_id,
                "text_zh": f"问题涉及：{task['question']} 对应的标准结论可由选项“{correct_text}”表达。",
                "text_en": f"For the question '{task['question']}', the standard conclusion is represented by the option '{correct_text}'.",
                "supported_claim_ids": [claim_id], "counterclaim_ids": [],
                "conditions": ["保留原题条件", "不改变选项顺序"],
            },
            {
                "evidence_unit_id": unit_ids[1], "source_id": source_id,
                "text_zh": f"核对此结论时需要同时检查题面中的限定条件，并把结论映射回原始选项。知识主题为{zh}。",
                "text_en": f"Verification must retain the conditions in the question and map the conclusion back to the original options. Topic: {en}.",
                "supported_claim_ids": [claim_id], "counterclaim_ids": [],
                "conditions": ["仅支持登记的 claim", "解释仍未经人工严谨性复核"],
            },
        ])
        contracts[task["task_id"]] = {
            "expected_claim_ids": [claim_id], "acceptable_support_claim_ids": [claim_id],
            "forbidden_claim_ids": [], "expected_source_ids": [source_id],
            "expected_evidence_unit_ids": unit_ids,
        }
    SOURCE_PATH.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sources), encoding="utf-8", newline="\n")
    UNIT_PATH.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in units), encoding="utf-8", newline="\n")
    CONTRACT_PATH.write_text(json.dumps(contracts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return sources, units, contracts


def validate(sources: list[dict], units: list[dict], contracts: dict[str, dict]) -> list[str]:
    errors: list[str] = []
    if len(sources) != 60: errors.append("source 数量不是 60。")
    if len(units) != 120: errors.append("evidence unit 数量不是 120。")
    if len(contracts) != 60: errors.append("task—claim 契约数量不是 60。")
    source_ids = {row["source_id"] for row in sources}
    unit_ids = {row["evidence_unit_id"] for row in units}
    claim_ids = {claim for row in sources for claim in row["claim_ids"]}
    if len(source_ids) != 60 or len(unit_ids) != 120 or len(claim_ids) != 60:
        errors.append("source、unit 或 claim ID 不唯一。")
    if any(row["source_id"] not in source_ids for row in units):
        errors.append("存在不属于已知 source 的 evidence unit。")
    if any(row.get("source_kind") != "project_authored_math_fact" for row in sources):
        errors.append("阶段七加载器拒绝非项目自编事实卡。")
    return errors


if __name__ == "__main__":
    built = build()
    found = validate(*built)
    if found: raise SystemExit("；".join(found))
    print(json.dumps({"source_count": len(built[0]), "unit_count": len(built[1])}, ensure_ascii=False))

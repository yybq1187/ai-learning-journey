"""阶段七 v5 结构化回答解析与上下文约束。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from task_data_v5 import PROJECT_ROOT


SCHEMA = json.loads((PROJECT_ROOT / "schemas" / "math_answer_v5.schema.json").read_text(encoding="utf-8"))
FIELDS = set(SCHEMA["required"])


@dataclass(frozen=True)
class ParseResultV5:
    passed: bool
    answer: dict[str, Any] | None
    errors: list[str]


def parse_structured_answer_v5(raw: str, *, task: dict[str, Any], variant: str,
                               provided_units: dict[str, dict[str, Any]]) -> ParseResultV5:
    errors: list[str] = []
    try:
        answer = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return ParseResultV5(False, None, ["json_parse_error"])
    if not isinstance(answer, dict):
        return ParseResultV5(False, None, ["schema_error: 顶层不是对象"])
    if set(answer) != FIELDS:
        errors.append("schema_error: 字段集合不等于 v5 契约")
    if answer.get("task_id") != task["task_id"]:
        errors.append("schema_error: task_id 不一致")
    valid_options = {chr(65 + index) for index in range(len(task["options"]))}
    if answer.get("selected_option") not in valid_options:
        errors.append("schema_error: selected_option 不在当前选项范围")
    confidence = answer.get("confidence_percent")
    if isinstance(confidence, bool) or not isinstance(confidence, int) or not 0 <= confidence <= 100:
        errors.append("schema_error: confidence_percent 必须是 0—100 整数")
    if not isinstance(answer.get("needs_review"), bool): errors.append("schema_error: needs_review 类型错误")
    for field in ("answer_value", "short_answer", "explanation_summary"):
        if not isinstance(answer.get(field), str): errors.append(f"schema_error: {field} 类型错误")
    if not isinstance(answer.get("knowledge_points"), list) or not all(isinstance(x, str) for x in answer.get("knowledge_points", [])):
        errors.append("schema_error: knowledge_points 类型错误")
    if answer.get("tool_evidence_ids") != []:
        errors.append("schema_error: Stage 7 禁止工具证据")
    citations = answer.get("citations")
    if not isinstance(citations, list):
        errors.append("schema_error: citations 类型错误"); citations = []
    if variant == "baseline_v5" and citations:
        errors.append("schema_error: baseline 不允许引用")
    if variant in {"bm25_v5", "hybrid_v5"} and not citations:
        errors.append("schema_error: 检索变体必须至少引用一项")
    for citation in citations:
        if not isinstance(citation, dict) or set(citation) != {"source_id", "evidence_unit_id", "claim_ids", "supports"}:
            errors.append("schema_error: citation 对象字段错误"); continue
        unit = provided_units.get(citation["evidence_unit_id"])
        if unit is None or unit.get("source_id") != citation["source_id"]:
            errors.append("schema_error: 引用 source/unit 未在本次上下文中提供"); continue
        claims = citation.get("claim_ids")
        if not isinstance(claims, list) or not claims or not set(claims).issubset(set(unit["supported_claim_ids"])):
            errors.append("schema_error: claim 不属于引用 unit")
        if citation.get("supports") not in {"answer_value", "explanation_summary"}:
            errors.append("schema_error: supports 无效")
    return ParseResultV5(not errors, answer, errors)

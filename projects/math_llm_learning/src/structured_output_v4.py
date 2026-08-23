"""阶段六类型化回答解析器与变体关系检查。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Mapping


VariantV4 = Literal["baseline_v4", "retrieval_v4", "retrieval_tool_v4"]
ANSWER_TYPES = {"rational", "decimal", "equation_solution", "symbolic_expression", "boolean", "concept"}
CONFIDENCE = {"low", "medium", "high"}
SUPPORT_TARGETS = {"answer_value", "short_answer", "explanation"}
REQUIRED_FIELDS = {
    "task_id", "answer_type", "answer_value", "short_answer", "explanation",
    "knowledge_points", "confidence", "needs_review", "citations", "tool_evidence_ids",
}
CITATION_FIELDS = {"source_id", "evidence_unit_id", "supports"}
CODE_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class ParseResultV4:
    answer: dict[str, Any] | None
    errors: list[str]

    @property
    def passed(self) -> bool:
        return self.answer is not None and not self.errors


def _string(value: Any, field: str, maximum: int) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return [f"{field} 必须是非空字符串。"]
    return [f"{field} 不能超过 {maximum} 个字符。"] if len(value) > maximum else []


def _string_list(value: Any, field: str, minimum: int, maximum: int) -> list[str]:
    if not isinstance(value, list):
        return [f"{field} 必须是列表。"]
    errors: list[str] = []
    if not minimum <= len(value) <= maximum:
        errors.append(f"{field} 必须包含 {minimum} 到 {maximum} 项。")
    strings = [item for item in value if isinstance(item, str)]
    if len(strings) != len(value) or any(not item.strip() for item in strings):
        errors.append(f"{field} 的每一项都必须是非空字符串。")
    if len(strings) != len(set(strings)):
        errors.append(f"{field} 不能包含重复项。")
    return errors


def validate_structured_answer_v4(
    payload: Any, *, expected_task_id: str, expected_answer_type: str, variant: VariantV4,
    provided_units_by_source: Mapping[str, Iterable[str]] | None = None,
    allowed_tool_evidence_ids: Iterable[str] = (),
) -> list[str]:
    if not isinstance(payload, dict):
        return ["顶层 JSON 必须是对象。"]
    errors: list[str] = []
    missing = sorted(REQUIRED_FIELDS - set(payload))
    extra = sorted(set(payload) - REQUIRED_FIELDS)
    if missing:
        errors.append("缺少字段：" + "、".join(missing) + "。")
    if extra:
        errors.append("出现未知字段：" + "、".join(extra) + "。")
    if missing:
        return errors
    if payload["task_id"] != expected_task_id:
        errors.append(f"task_id 必须是 {expected_task_id}。")
    if payload["answer_type"] not in ANSWER_TYPES:
        errors.append("answer_type 不在阶段六有限枚举中。")
    if payload["answer_type"] != expected_answer_type:
        errors.append(f"answer_type 必须与任务契约一致：{expected_answer_type}。")
    errors.extend(_string(payload["answer_value"], "answer_value", 240))
    errors.extend(_string(payload["short_answer"], "short_answer", 400))
    errors.extend(_string(payload["explanation"], "explanation", 1800))
    errors.extend(_string_list(payload["knowledge_points"], "knowledge_points", 1, 6))
    if payload["confidence"] not in CONFIDENCE:
        errors.append("confidence 必须是 low、medium 或 high。")
    if type(payload["needs_review"]) is not bool:
        errors.append("needs_review 必须是布尔值。")
    provided = {source: set(units) for source, units in (provided_units_by_source or {}).items()}
    citations = payload["citations"]
    if not isinstance(citations, list):
        errors.append("citations 必须是列表。")
    else:
        if len(citations) > 6:
            errors.append("citations 最多包含 6 项。")
        seen: set[tuple[str, str, str]] = set()
        for index, citation in enumerate(citations, start=1):
            if not isinstance(citation, dict) or set(citation) != CITATION_FIELDS:
                errors.append(f"第 {index} 个 citation 字段不完整或含未知字段。")
                continue
            source_id, unit_id, supports = (citation.get("source_id"), citation.get("evidence_unit_id"), citation.get("supports"))
            if not all(isinstance(value, str) and value.strip() for value in (source_id, unit_id, supports)):
                errors.append(f"第 {index} 个 citation 的三个字段都必须是非空字符串。")
                continue
            key = (source_id, unit_id, supports)
            if key in seen:
                errors.append("citations 不能包含完全重复的引用声明。")
            seen.add(key)
            if supports not in SUPPORT_TARGETS:
                errors.append(f"第 {index} 个 citation 的 supports 无效。")
            if source_id not in provided:
                errors.append(f"引用了未提供的 source_id：{source_id}。")
            elif unit_id not in provided[source_id]:
                errors.append(f"evidence unit 未由该 source 提供：{source_id} / {unit_id}。")
        if variant == "baseline_v4" and citations:
            errors.append("baseline_v4 的 citations 必须为空列表。")
        if variant != "baseline_v4" and not citations:
            errors.append(f"{variant} 至少需要一个细粒度资料引用。")
    evidence_ids = payload["tool_evidence_ids"]
    errors.extend(_string_list(evidence_ids, "tool_evidence_ids", 0, 1))
    if isinstance(evidence_ids, list) and all(isinstance(item, str) for item in evidence_ids):
        allowed = set(allowed_tool_evidence_ids)
        if variant == "retrieval_tool_v4":
            if len(allowed) != 1 or set(evidence_ids) != allowed:
                errors.append("retrieval_tool_v4 必须恰好引用当前任务提供的一条工具证据。")
        elif evidence_ids:
            errors.append(f"{variant} 的 tool_evidence_ids 必须为空列表。")
    return list(dict.fromkeys(errors))


def parse_structured_answer_v4(
    raw_response: str, *, expected_task_id: str, expected_answer_type: str,
    variant: VariantV4, provided_units_by_source: Mapping[str, Iterable[str]] | None = None,
    allowed_tool_evidence_ids: Iterable[str] = (),
) -> ParseResultV4:
    if not isinstance(raw_response, str) or not raw_response.strip():
        return ParseResultV4(None, ["模型响应为空。"])
    match = CODE_FENCE.fullmatch(raw_response)
    text = match.group(1).strip() if match else raw_response.strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        return ParseResultV4(None, [f"JSON 解析失败：{exc.msg}。"])
    errors = validate_structured_answer_v4(
        payload, expected_task_id=expected_task_id, expected_answer_type=expected_answer_type,
        variant=variant, provided_units_by_source=provided_units_by_source,
        allowed_tool_evidence_ids=allowed_tool_evidence_ids,
    )
    return ParseResultV4(payload if isinstance(payload, dict) else None, errors)

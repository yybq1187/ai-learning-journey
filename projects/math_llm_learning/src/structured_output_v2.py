"""解析阶段四短答案优先的结构化回答。

这个模块与阶段二的 ``structured_output.py`` 并存。分开实现可以保证历史实验仍按
原契约复现，同时让我清楚看到阶段四新增的引用和工具证据约束。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Literal


VariantV2 = Literal["baseline_v2", "retrieval_v2", "retrieval_tool_v2"]
REQUIRED_FIELDS = {
    "task_id",
    "short_answer",
    "explanation",
    "knowledge_points",
    "confidence",
    "needs_review",
    "citations",
    "tool_evidence_ids",
}
ALLOWED_CONFIDENCE = {"high", "medium", "low"}
CODE_FENCE_PATTERN = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.IGNORECASE | re.DOTALL
)


@dataclass(frozen=True)
class ParseResultV2:
    """同时保留可读取对象和全部结构错误。"""

    answer: dict[str, Any] | None
    errors: list[str]

    @property
    def passed(self) -> bool:
        return self.answer is not None and not self.errors


def _string_list(value: Any, field: str, minimum: int, maximum: int | None) -> list[str]:
    if not isinstance(value, list):
        return [f"{field} 必须是列表。"]
    errors: list[str] = []
    if len(value) < minimum or (maximum is not None and len(value) > maximum):
        upper = "不限" if maximum is None else str(maximum)
        errors.append(f"{field} 必须包含 {minimum} 到 {upper} 项。")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        errors.append(f"{field} 的每一项都必须是非空字符串。")
    if len(value) != len(set(item for item in value if isinstance(item, str))):
        errors.append(f"{field} 不能包含重复项。")
    return errors


def validate_structured_answer_v2(
    payload: Any,
    *,
    expected_task_id: str,
    variant: VariantV2,
    allowed_source_ids: Iterable[str] = (),
    allowed_tool_evidence_ids: Iterable[str] = (),
) -> list[str]:
    """校验统一 v2 字段，并按实验变体限制引用和工具证据。"""
    if not isinstance(payload, dict):
        return ["顶层 JSON 必须是对象。"]
    errors: list[str] = []
    fields = set(payload)
    missing = sorted(REQUIRED_FIELDS - fields)
    additional = sorted(fields - REQUIRED_FIELDS)
    if missing:
        errors.append("缺少字段：" + ", ".join(missing) + "。")
    if additional:
        errors.append("出现未定义字段：" + ", ".join(additional) + "。")
    if missing:
        return errors

    if payload["task_id"] != expected_task_id:
        errors.append(f"task_id 必须与输入任务一致：{expected_task_id}。")
    for field, maximum in (("short_answer", 240), ("explanation", 1600)):
        value = payload[field]
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{field} 必须是非空字符串。")
        elif len(value) > maximum:
            errors.append(f"{field} 不能超过 {maximum} 个字符。")
    errors.extend(_string_list(payload["knowledge_points"], "knowledge_points", 1, 5))
    if payload["confidence"] not in ALLOWED_CONFIDENCE:
        errors.append("confidence 必须是 high、medium 或 low。")
    if type(payload["needs_review"]) is not bool:
        errors.append("needs_review 必须是布尔值。")

    citations = payload["citations"]
    errors.extend(_string_list(citations, "citations", 0, None))
    allowed_sources = set(allowed_source_ids)
    if isinstance(citations, list) and all(isinstance(item, str) for item in citations):
        unknown = sorted(set(citations) - allowed_sources)
        if unknown:
            errors.append("引用了未提供的 source_id：" + ", ".join(unknown) + "。")
        if variant == "baseline_v2" and citations:
            errors.append("baseline_v2 的 citations 必须为空列表。")
        if variant != "baseline_v2" and not citations:
            errors.append(f"{variant} 至少需要一个资料引用。")

    evidence_ids = payload["tool_evidence_ids"]
    errors.extend(_string_list(evidence_ids, "tool_evidence_ids", 0, 1))
    allowed_evidence = set(allowed_tool_evidence_ids)
    if isinstance(evidence_ids, list) and all(isinstance(item, str) for item in evidence_ids):
        unknown = sorted(set(evidence_ids) - allowed_evidence)
        if unknown:
            errors.append("引用了未提供的工具证据：" + ", ".join(unknown) + "。")
        if variant == "retrieval_tool_v2":
            if set(evidence_ids) != allowed_evidence or len(evidence_ids) != 1:
                errors.append("retrieval_tool_v2 必须恰好引用当前任务的一条工具证据。")
        elif evidence_ids:
            errors.append(f"{variant} 的 tool_evidence_ids 必须为空列表。")
    return errors


def parse_structured_answer_v2(
    raw_response: str,
    *,
    expected_task_id: str,
    variant: VariantV2,
    allowed_source_ids: Iterable[str] = (),
    allowed_tool_evidence_ids: Iterable[str] = (),
) -> ParseResultV2:
    """解析纯 JSON 或单层 JSON 围栏，不从普通说明中猜测对象。"""
    if not isinstance(raw_response, str) or not raw_response.strip():
        return ParseResultV2(None, ["模型响应为空。"])
    match = CODE_FENCE_PATTERN.fullmatch(raw_response)
    json_text = match.group(1).strip() if match else raw_response.strip()
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        return ParseResultV2(
            None,
            [f"JSON 解析失败：第 {exc.lineno} 行第 {exc.colno} 列，{exc.msg}。"],
        )
    errors = validate_structured_answer_v2(
        payload,
        expected_task_id=expected_task_id,
        variant=variant,
        allowed_source_ids=allowed_source_ids,
        allowed_tool_evidence_ids=allowed_tool_evidence_ids,
    )
    return ParseResultV2(payload if isinstance(payload, dict) else None, errors)

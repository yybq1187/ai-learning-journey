"""解析并校验阶段二数学回答的结构化 JSON。

当前实现只使用 Python 标准库，目的是让我能逐条看清每个字段为什么通过或失败。
后续接入模型厂商的原生结构化输出时，这层校验仍作为本地防线保留。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable


REQUIRED_FIELDS = {
    "task_id",
    "final_answer",
    "solution_outline",
    "knowledge_points",
    "confidence",
    "needs_review",
    "citations",
}
ALLOWED_CONFIDENCE = {"high", "medium", "low"}
CODE_FENCE_PATTERN = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class ParseResult:
    """保存 JSON 对象和全部结构错误。

    JSON 语法正确但 Schema 不合规时仍保留 ``answer``，让评测层能够同时暴露
    “结构错误”和“可读取字段中的答案错误”。只有空响应或 JSON 语法错误没有对象。
    """

    answer: dict[str, Any] | None
    errors: list[str]

    @property
    def passed(self) -> bool:
        """只有存在回答且没有错误时才视为结构检查通过。"""
        return self.answer is not None and not self.errors


def _strip_optional_code_fence(raw_response: str) -> str:
    """兼容模型偶尔添加的单层 JSON 代码围栏，但不从普通说明中猜测 JSON。"""
    match = CODE_FENCE_PATTERN.fullmatch(raw_response)
    return match.group(1).strip() if match else raw_response.strip()


def _validate_string_list(value: Any, field: str, minimum: int, maximum: int) -> list[str]:
    """检查列表长度以及每个元素是否为非空字符串。"""
    if not isinstance(value, list):
        return [f"{field} 必须是列表。"]
    errors: list[str] = []
    if not minimum <= len(value) <= maximum:
        errors.append(f"{field} 必须包含 {minimum} 到 {maximum} 项。")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        errors.append(f"{field} 的每一项都必须是非空字符串。")
    return errors


def validate_structured_answer(
    payload: Any,
    expected_task_id: str,
    allowed_source_ids: Iterable[str] = (),
) -> list[str]:
    """逐字段校验回答，并限制引用只能指向实际提供给模型的资料。"""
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
        # 缺字段时继续访问会产生连锁 KeyError；先返回最直接的模式错误。
        return errors

    task_id = payload["task_id"]
    if not isinstance(task_id, str) or task_id != expected_task_id:
        errors.append(f"task_id 必须与输入任务一致：{expected_task_id}。")
    if not isinstance(payload["final_answer"], str) or not payload["final_answer"].strip():
        errors.append("final_answer 必须是非空字符串。")
    errors.extend(_validate_string_list(payload["solution_outline"], "solution_outline", 1, 4))
    errors.extend(_validate_string_list(payload["knowledge_points"], "knowledge_points", 1, 5))
    if payload["confidence"] not in ALLOWED_CONFIDENCE:
        errors.append("confidence 必须是 high、medium 或 low。")
    if type(payload["needs_review"]) is not bool:
        errors.append("needs_review 必须是布尔值。")

    allowed_sources = set(allowed_source_ids)
    citations = payload["citations"]
    if not isinstance(citations, list):
        errors.append("citations 必须是列表。")
    else:
        seen_sources: set[str] = set()
        for index, citation in enumerate(citations):
            prefix = f"citations[{index}]"
            if not isinstance(citation, dict) or set(citation) != {"source_id", "claim"}:
                errors.append(prefix + " 必须只包含 source_id 和 claim。")
                continue
            source_id = citation["source_id"]
            claim = citation["claim"]
            if not isinstance(source_id, str) or not source_id.strip():
                errors.append(prefix + ".source_id 必须是非空字符串。")
            elif source_id not in allowed_sources:
                errors.append(prefix + f" 引用了未提供的 source_id：{source_id}。")
            elif source_id in seen_sources:
                errors.append(prefix + f" 重复引用 source_id：{source_id}。")
            else:
                seen_sources.add(source_id)
            if not isinstance(claim, str) or not claim.strip():
                errors.append(prefix + ".claim 必须是非空字符串。")
    return errors


def parse_structured_answer(
    raw_response: str,
    expected_task_id: str,
    allowed_source_ids: Iterable[str] = (),
) -> ParseResult:
    """解析纯 JSON 或单层代码围栏，并返回可学习的全部结构错误。"""
    if not isinstance(raw_response, str) or not raw_response.strip():
        return ParseResult(None, ["模型响应为空。"])
    json_text = _strip_optional_code_fence(raw_response)
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        return ParseResult(None, [f"JSON 解析失败：第 {exc.lineno} 行第 {exc.colno} 列，{exc.msg}。"])
    errors = validate_structured_answer(payload, expected_task_id, allowed_source_ids)
    return ParseResult(payload if isinstance(payload, dict) else None, errors)

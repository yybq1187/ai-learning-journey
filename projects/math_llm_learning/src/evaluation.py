"""对结构化数学回答执行透明、有限的自动评测。

自动规则只检查确定性字符串或关键词覆盖。它不会判断推导是否严谨、引用内容是否
真正支持结论，也不会替代人工数学审阅。结构、答案与引用因此分别保留指标。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from structured_output import ParseResult


ERROR_TYPES = {
    "api_error",
    "empty_response",
    "json_parse_error",
    "schema_error",
    "exact_answer_mismatch",
    "required_keyword_missing",
    "high_confidence_automatic_failure",
    "model_requested_review",
    "citation_missing",
    "citation_unknown",
    "explanation_not_manually_reviewed",
}
TAXONOMY_ORDER = (
    "api_error",
    "empty_response",
    "json_parse_error",
    "schema_error",
    "exact_answer_mismatch",
    "required_keyword_missing",
    "high_confidence_automatic_failure",
    "model_requested_review",
    "citation_missing",
    "citation_unknown",
    "explanation_not_manually_reviewed",
)


@dataclass(frozen=True)
class EvaluationResult:
    """保存单条回答的结构、答案、引用与复核信号。"""

    structure_passed: bool
    answer_passed: bool | None
    matched_keywords: list[str]
    missing_keywords: list[str]
    needs_review: bool | None
    confidence: str | None
    high_confidence_failure: bool
    citation_id_valid: bool | None
    citation_present: bool
    error_types: list[str]
    scope_note: str

    def to_dict(self) -> dict[str, Any]:
        """转换为适合 JSONL 日志和公开报告的普通字典。"""
        return asdict(self)


def normalize_exact_text(value: str) -> str:
    """按 NFKC、大小写与空白规则规范化精确答案。

    这里不会化简公式、计算数值等价或猜测单位，因此 ``2x`` 与 ``2x^1`` 仍是
    不同答案。这样规则虽然保守，但每次通过或失败都有确定原因。
    """
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", "", normalized)


def _answer_text(payload: dict[str, Any] | None) -> str:
    """拼接可解释字段，供关键词 rubric 检查概念覆盖。"""
    if not payload:
        return ""
    parts: list[str] = []
    for field in ("final_answer", "solution_outline", "knowledge_points"):
        value = payload.get(field)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            parts.extend(item for item in value if isinstance(item, str))
    return "\n".join(parts)


def _citation_state(
    payload: dict[str, Any] | None,
    allowed_source_ids: Iterable[str],
) -> tuple[bool | None, bool, bool]:
    """返回引用 ID 合法性、引用是否存在、是否出现未知来源。"""
    if payload is None or "citations" not in payload:
        return None, False, False
    citations = payload.get("citations")
    if not isinstance(citations, list):
        return False, False, False
    allowed = set(allowed_source_ids)
    source_ids: list[str] = []
    malformed = False
    for citation in citations:
        if not isinstance(citation, dict) or not isinstance(citation.get("source_id"), str):
            malformed = True
            continue
        source_ids.append(citation["source_id"])
    unknown = any(source_id not in allowed for source_id in source_ids)
    return not malformed and not unknown, bool(citations), unknown


def evaluate_response(
    task: dict[str, Any],
    call_status: str,
    parsed: ParseResult | None,
    variant: str,
    allowed_source_ids: Iterable[str] = (),
) -> EvaluationResult:
    """评测一条调用结果，并使用固定枚举给出可复查的错误分类。"""
    payload = parsed.answer if parsed else None
    structure_errors = parsed.errors if parsed else []
    structure_passed = call_status == "success" and parsed is not None and parsed.passed
    error_types: list[str] = []

    if call_status == "api_error":
        error_types.append("api_error")
    elif call_status == "empty_response":
        error_types.append("empty_response")
    elif structure_errors:
        if any(error.startswith("JSON 解析失败") for error in structure_errors):
            error_types.append("json_parse_error")
        else:
            error_types.append("schema_error")

    evaluation = task["evaluation"]
    answer_kind = evaluation["answer_kind"]
    answer_passed: bool | None = None
    matched_keywords: list[str] = []
    missing_keywords: list[str] = []

    final_answer = payload.get("final_answer") if payload else None
    if answer_kind == "exact":
        if isinstance(final_answer, str) and final_answer.strip():
            answer_passed = normalize_exact_text(final_answer) == normalize_exact_text(
                evaluation["reference_answer"]
            )
            if not answer_passed:
                error_types.append("exact_answer_mismatch")
    else:
        candidate = normalize_exact_text(_answer_text(payload))
        if payload is not None:
            for keyword in evaluation["required_keywords"]:
                if normalize_exact_text(keyword) in candidate:
                    matched_keywords.append(keyword)
                else:
                    missing_keywords.append(keyword)
            answer_passed = not missing_keywords
            if missing_keywords:
                error_types.append("required_keyword_missing")
        # 没有人工复核时，解释题无论关键词是否齐全都必须保留这个边界标签。
        error_types.append("explanation_not_manually_reviewed")

    confidence = payload.get("confidence") if payload and isinstance(payload.get("confidence"), str) else None
    needs_review = payload.get("needs_review") if payload and type(payload.get("needs_review")) is bool else None
    high_confidence_failure = confidence == "high" and answer_passed is False
    if high_confidence_failure:
        error_types.append("high_confidence_automatic_failure")
    if needs_review is True:
        error_types.append("model_requested_review")

    citation_id_valid, citation_present, citation_unknown = _citation_state(payload, allowed_source_ids)
    if variant == "retrieval" and payload is not None and not citation_present:
        error_types.append("citation_missing")
    if citation_unknown:
        error_types.append("citation_unknown")

    # 维持固定、稳定的枚举顺序，便于回归样例和逐次实验直接比较。
    ordered_errors = [error for error in TAXONOMY_ORDER if error in error_types]
    return EvaluationResult(
        structure_passed=structure_passed,
        answer_passed=answer_passed,
        matched_keywords=matched_keywords,
        missing_keywords=missing_keywords,
        needs_review=needs_review,
        confidence=confidence,
        high_confidence_failure=high_confidence_failure,
        citation_id_valid=citation_id_valid,
        citation_present=citation_present,
        error_types=ordered_errors,
        scope_note="自动规则不判断证明严谨性、解释完整性或引用内容支持度。",
    )

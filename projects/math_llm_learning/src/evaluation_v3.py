"""阶段五预冻结类型化答案、引用与工具一致性评测器。

评测方法完全由任务契约决定，模型返回的 ``answer_type`` 只用于结构一致性检查，
不能选择更宽松的评分规则。每一层都保留规范化步骤和有限能力边界；无法安全解析
符号表达式时返回 ``needs_review``，不会猜测通过或失败。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Iterable, Literal, Mapping

from symbolic_verification import check_symbolic_equivalence
from structured_output_v3 import VariantV3


AutomaticStatus = Literal["passed", "failed", "needs_review", "not_checked"]
MAX_NUMERIC_LENGTH = 120
TERMINAL_PUNCTUATION = r"[。.!！?？;；,，]+$"


@dataclass(frozen=True)
class TypedEvaluationV3:
    structure_passed: bool
    typed_answer_passed: bool | None
    automatic_status: AutomaticStatus
    automatic_decision_made: bool
    answer_type: str
    candidate_normalized: str | None
    reference_normalized: str
    normalization_steps: list[str]
    verification_method: str
    matched_concept_groups: list[str]
    missing_concept_groups: list[str]
    evidence: list[dict[str, Any]]
    confidence: str | None
    needs_review: bool
    high_confidence_failure: bool
    explanation_review_status: str
    error_types: list[str]
    scope_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CitationEvaluationV3:
    citation_present: bool
    citation_source_known: bool | None
    citation_source_retrieved: bool | None
    citation_unit_known: bool | None
    citation_unit_belongs_to_source: bool | None
    citation_unit_provided: bool | None
    citation_expected_relevant: bool | None
    cited_source_ids: list[str]
    cited_evidence_unit_ids: list[str]
    error_types: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_surface(value: str) -> tuple[str, list[str]]:
    """统一外围格式并记录真正发生的步骤，不删除数学核心内容。"""
    steps: list[str] = []
    current = value.strip()
    if current != value:
        steps.append("trim_outer_whitespace")
    replaced = current
    for source, target in {
        "＝": "=", "−": "-", "–": "-", "×": "*", "·": "*", "÷": "/",
        "²": "^2", "³": "^3",
    }.items():
        replaced = replaced.replace(source, target)
    if replaced != current:
        steps.append("math_character_normalization")
    normalized = unicodedata.normalize("NFKC", replaced)
    if normalized != replaced:
        steps.append("unicode_nfkc")
    unwrapped = normalized.replace("\\(", "").replace("\\)", "").replace("$", "")
    if unwrapped != normalized:
        steps.append("remove_math_wrappers")
    compact = re.sub(r"\s+", "", unwrapped).casefold()
    if compact != unwrapped:
        steps.append("casefold_or_whitespace")
    no_prefix = re.sub(
        r"^(?:最终答案|答案|答|最终结果|结果|解)(?:为|是|等于|[:：=])?",
        "",
        compact,
    )
    if no_prefix != compact:
        steps.append("remove_answer_prefix")
    final = re.sub(TERMINAL_PUNCTUATION, "", no_prefix)
    if final != no_prefix:
        steps.append("remove_terminal_punctuation")
    return final, steps


def _parse_fraction(value: str) -> Fraction | None:
    text, _ = normalize_surface(value)
    if len(text) > MAX_NUMERIC_LENGTH or text.lower() in {"nan", "inf", "infinity", "+inf", "-inf"}:
        return None
    if re.fullmatch(r"[+-]?\d+", text):
        return Fraction(int(text))
    match = re.fullmatch(r"([+-]?\d+)/([+-]?\d+)", text)
    if match:
        denominator = int(match.group(2))
        return None if denominator == 0 else Fraction(int(match.group(1)), denominator)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)", text):
        try:
            decimal = Decimal(text)
        except InvalidOperation:
            return None
        return Fraction(decimal) if decimal.is_finite() else None
    return None


def _decimal_reference(value: str) -> Decimal | None:
    text, _ = normalize_surface(value)
    try:
        result = Decimal(text)
    except InvalidOperation:
        return None
    return result if result.is_finite() else None


def _equation_value(value: str, allowed_variables: list[str]) -> tuple[str | None, list[str], str | None]:
    text, steps = normalize_surface(value)
    text_without_prefix = re.sub(r"^(?:解为|根为)", "", text)
    if text_without_prefix != text:
        steps.append("remove_equation_prefix")
        text = text_without_prefix
    if text.count("=") > 1:
        return None, steps, "multiple_equal_signs"
    variable: str | None = None
    numeric = text
    if "=" in text:
        left, right = text.split("=", 1)
        if not re.fullmatch(r"[a-zA-Z]", left):
            return None, steps, "invalid_equation_left_side"
        variable = left
        numeric = right
    if numeric.casefold() in {"nan", "inf", "infinity", "+inf", "-inf", "+infinity", "-infinity"}:
        return None, steps, "non_finite_number"
    names = set(re.findall(r"[a-zA-Z]+", numeric))
    if names:
        return None, steps, "unknown_variable"
    if variable is not None and variable not in allowed_variables:
        return None, steps, "unknown_variable"
    number = _parse_fraction(numeric)
    if number is None:
        return None, steps, "equation_value_parse_unsupported"
    canonical_variable = variable or (allowed_variables[0] if len(allowed_variables) == 1 else None)
    if canonical_variable is None:
        return None, steps, "equation_variable_ambiguous"
    return f"{canonical_variable}={number}", steps, None


def _boolean_value(value: str) -> tuple[bool | None, list[str]]:
    text, steps = normalize_surface(value)
    truthy = {"true", "yes", "是", "成立"}
    falsy = {"false", "no", "否", "不成立"}
    return (True, steps) if text in truthy else (False, steps) if text in falsy else (None, steps)


def _concept_text(payload: dict[str, Any]) -> str:
    parts: list[str] = []
    for field in ("answer_value", "short_answer", "explanation", "knowledge_points"):
        value = payload.get(field)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            parts.extend(item for item in value if isinstance(item, str))
    return unicodedata.normalize("NFKC", "\n".join(parts)).casefold()


def _concept_check(
    payload: dict[str, Any], groups: list[dict[str, Any]]
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    text = _concept_text(payload)
    compact = re.sub(r"\s+", "", text)
    matched: list[str] = []
    missing: list[str] = []
    evidence: list[dict[str, Any]] = []
    for group in groups:
        group_id = str(group["group_id"])
        forms = [unicodedata.normalize("NFKC", form).casefold() for form in group["accepted_forms"]]
        hit = next((form for form in forms if re.sub(r"\s+", "", form) in compact), None)
        if hit is None:
            missing.append(group_id)
            evidence.append({"layer": "concept_group", "group_id": group_id, "status": "missing"})
        else:
            matched.append(group_id)
            evidence.append({"layer": "concept_group", "group_id": group_id, "status": "matched", "matched_form": hit})
    return matched, missing, evidence


def evaluate_typed_answer_v3(
    task: dict[str, Any],
    payload: dict[str, Any] | None,
    *,
    structure_passed: bool,
    reference_override: str | None = None,
) -> TypedEvaluationV3:
    """按任务 answer_type 给出 passed/failed/needs_review，并保留证据。"""
    answer_type = task["answer_type"]
    reference = str(reference_override if reference_override is not None else task["reference_value"])
    reference_normalized, _ = normalize_surface(reference)
    candidate = payload.get("answer_value") if payload and isinstance(payload.get("answer_value"), str) else None
    confidence = payload.get("confidence") if payload and isinstance(payload.get("confidence"), str) else None
    model_needs_review = bool(payload.get("needs_review")) if payload else False
    errors: list[str] = []
    evidence: list[dict[str, Any]] = []
    matched: list[str] = []
    missing: list[str] = []
    steps: list[str] = []
    candidate_normalized: str | None = None
    status: AutomaticStatus = "not_checked"
    method = task["evaluation_method"]

    if not structure_passed or candidate is None or not candidate.strip():
        errors.append("structure_or_answer_missing")
    elif answer_type == "rational":
        candidate_value = _parse_fraction(candidate)
        reference_value = _parse_fraction(reference)
        candidate_normalized, steps = normalize_surface(candidate)
        if candidate_value is None or reference_value is None:
            status = "needs_review"
            errors.append("rational_parse_unsupported")
        else:
            status = "passed" if candidate_value == reference_value else "failed"
            evidence.append({"layer": "rational", "candidate": str(candidate_value), "reference": str(reference_value)})
    elif answer_type == "decimal":
        candidate_value = _parse_fraction(candidate)
        reference_decimal = _decimal_reference(reference)
        tolerance = Decimal(task["absolute_tolerance"])
        candidate_normalized, steps = normalize_surface(candidate)
        if candidate_value is None or reference_decimal is None:
            status = "needs_review"
            errors.append("decimal_parse_unsupported")
        else:
            delta = abs(candidate_value - Fraction(reference_decimal))
            status = "passed" if delta <= Fraction(tolerance) else "failed"
            evidence.append({"layer": "decimal", "candidate": str(candidate_value), "reference": str(reference_decimal), "absolute_tolerance": str(tolerance), "absolute_error": str(delta)})
    elif answer_type == "equation_solution":
        candidate_normalized, steps, candidate_error = _equation_value(candidate, task["allowed_variables"])
        reference_equation, _, reference_error = _equation_value(reference, task["allowed_variables"])
        if candidate_error or reference_error:
            status = "needs_review" if candidate_error != "unknown_variable" else "failed"
            errors.append(candidate_error or reference_error or "equation_parse_unsupported")
        else:
            status = "passed" if candidate_normalized == reference_equation else "failed"
            evidence.append({"layer": "equation_solution", "candidate": candidate_normalized, "reference": reference_equation})
    elif answer_type == "symbolic_expression":
        candidate_normalized, steps = normalize_surface(candidate)
        check = check_symbolic_equivalence(
            candidate,
            reference,
            allowed_symbols=task["allowed_variables"],
            timeout_ms=250,
        )
        evidence.append({"layer": "symbolic_expression", **check.to_dict()})
        if check.status == "equivalent":
            status = "passed"
        elif check.status == "not_equivalent":
            status = "failed"
        else:
            status = "needs_review"
            errors.append(f"symbolic_{check.status}")
    elif answer_type == "boolean":
        candidate_value, steps = _boolean_value(candidate)
        reference_value, _ = _boolean_value(reference)
        candidate_normalized = str(candidate_value).lower() if candidate_value is not None else None
        if candidate_value is None or reference_value is None:
            status = "needs_review"
            errors.append("boolean_parse_unsupported")
        else:
            status = "passed" if candidate_value == reference_value else "failed"
            evidence.append({"layer": "boolean", "candidate": candidate_value, "reference": reference_value})
    elif answer_type == "concept":
        candidate_normalized, steps = normalize_surface(candidate)
        matched, missing, concept_evidence = _concept_check(payload, task["concept_groups"])
        evidence.extend(concept_evidence)
        status = "passed" if not missing else "failed"
        if missing:
            errors.append("concept_group_missing")
    else:
        status = "needs_review"
        errors.append("unknown_answer_type")

    automatic_decision = status in {"passed", "failed"}
    passed = True if status == "passed" else False if status == "failed" else None
    if status == "failed":
        errors.append("typed_answer_mismatch")
    high_confidence_failure = confidence == "high" and status == "failed"
    if high_confidence_failure:
        errors.append("high_confidence_automatic_failure")
    if model_needs_review:
        errors.append("model_requested_review")
    return TypedEvaluationV3(
        structure_passed=structure_passed,
        typed_answer_passed=passed,
        automatic_status=status,
        automatic_decision_made=automatic_decision,
        answer_type=answer_type,
        candidate_normalized=candidate_normalized,
        reference_normalized=reference_normalized,
        normalization_steps=list(dict.fromkeys(steps)),
        verification_method=method,
        matched_concept_groups=matched,
        missing_concept_groups=missing,
        evidence=evidence,
        confidence=confidence,
        needs_review=model_needs_review or status in {"needs_review", "not_checked"},
        high_confidence_failure=high_confidence_failure,
        explanation_review_status="not_manually_reviewed",
        error_types=list(dict.fromkeys(errors)),
        scope_note=(
            "自动规则只判断类型化核心答案或预定义概念表达覆盖；"
            "explanation 未经人工严谨性复核。"
        ),
    )


def evaluate_citations_v3(
    payload: dict[str, Any] | None,
    *,
    variant: VariantV3,
    all_units_by_source: Mapping[str, Iterable[str]],
    retrieved_source_ids: Iterable[str] = (),
    provided_unit_ids: Iterable[str] = (),
    expected_source_ids: Iterable[str] = (),
    expected_unit_ids: Iterable[str] = (),
) -> CitationEvaluationV3:
    citations = payload.get("citations") if payload else None
    valid_objects = [citation for citation in citations if isinstance(citation, dict)] if isinstance(citations, list) else []
    source_ids = [str(citation.get("source_id", "")) for citation in valid_objects]
    unit_ids = [str(citation.get("evidence_unit_id", "")) for citation in valid_objects]
    present = bool(valid_objects)
    if variant == "baseline_v3":
        errors = ["citation_unexpected"] if present else []
        return CitationEvaluationV3(
            present, not present, not present, not present, not present, not present, None,
            source_ids, unit_ids, errors,
        )
    all_units = {source: set(units) for source, units in all_units_by_source.items()}
    known_source = present and all(source in all_units for source in source_ids)
    retrieved = present and all(source in set(retrieved_source_ids) for source in source_ids)
    unit_known = present and all(any(unit in units for units in all_units.values()) for unit in unit_ids)
    belongs = present and all(
        source in all_units and unit in all_units[source]
        for source, unit in zip(source_ids, unit_ids)
    )
    provided = present and all(unit in set(provided_unit_ids) for unit in unit_ids)
    expected = present and any(
        source in set(expected_source_ids) or unit in set(expected_unit_ids)
        for source, unit in zip(source_ids, unit_ids)
    )
    checks = {
        "citation_missing": present,
        "citation_source_unknown": known_source,
        "citation_source_not_retrieved": retrieved,
        "citation_unit_unknown": unit_known,
        "citation_unit_wrong_source": belongs,
        "citation_unit_not_provided": provided,
        "citation_not_expected_relevant": expected,
    }
    errors = [name for name, passed in checks.items() if not passed]
    return CitationEvaluationV3(
        present, known_source, retrieved, unit_known, belongs, provided, expected,
        source_ids, unit_ids, errors,
    )


def automatic_decision_coverage(evaluations: Iterable[Mapping[str, Any]]) -> dict[str, int | float]:
    """按计划定义：分母只包含结构成功回答。"""
    records = [item for item in evaluations if item.get("structure_passed") is True]
    decided = sum(item.get("automatic_decision_made") is True for item in records)
    total = len(records)
    return {"numerator": decided, "denominator": total, "ratio": decided / total if total else 0.0}

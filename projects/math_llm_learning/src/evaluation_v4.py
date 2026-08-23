"""阶段六统一数学值与预注册概念语法评测器。

本模块只处理事先登记的有限答案类型。无法安全解析或概念证据不足时返回
``needs_review``，不会从长篇文本中猜测数学对象，也不会把概念覆盖包装成证明审阅。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Literal, Mapping

from symbolic_verification import check_symbolic_equivalence


AutomaticStatus = Literal["passed", "failed", "needs_review", "not_checked"]
CanonicalStatus = Literal["parsed", "ambiguous", "rejected"]
MAX_VALUE_LENGTH = 120
TERMINAL_PUNCTUATION = r"[。.!！?？;；,，]+$"
NEGATION_TOKENS = ("不需要", "不一定", "不能", "并非", "不是", "未", "无法", "没有", "不必", "不")


@dataclass(frozen=True)
class CanonicalMathValue:
    status: CanonicalStatus
    domain: str
    original_text: str
    normalized_text: str
    exact_fraction: str | None = None
    exact_decimal: str | None = None
    symbolic_text: str | None = None
    variable: str | None = None
    normalization_steps: tuple[str, ...] = ()
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["normalization_steps"] = list(self.normalization_steps)
        return value


@dataclass(frozen=True)
class EvaluationV4Result:
    structure_passed: bool
    typed_answer_passed: bool | None
    automatic_status: AutomaticStatus
    automatic_decision_made: bool
    canonicalization_status: str
    canonical_value: dict[str, Any] | None
    comparison_domain: str
    cross_representation_bridge_used: bool
    normalization_steps: list[str]
    verification_method: str
    matched_required_concepts: list[str]
    missing_required_concepts: list[str]
    matched_forbidden_claims: list[str]
    negated_concept_mentions: list[str]
    conflicting_claims: list[str]
    ambiguous_mentions: list[str]
    high_confidence_failure: bool
    needs_review: bool
    explanation_review_status: str = "not_manually_reviewed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_surface_v4(value: str) -> tuple[str, list[str]]:
    if not isinstance(value, str):
        return "", ["输入不是字符串"]
    text = value.strip()
    steps: list[str] = []
    replacements = {"＝": "=", "−": "-", "–": "-", "×": "*", "·": "*", "÷": "/", "²": "^2", "³": "^3"}
    for source, target in replacements.items():
        if source in text:
            text = text.replace(source, target)
            steps.append(f"替换 {source} 为 {target}")
    normalized = unicodedata.normalize("NFKC", text)
    if normalized != text:
        steps.append("Unicode NFKC")
    text = normalized
    compact = re.sub(r"\s+", "", text)
    if compact != text:
        steps.append("移除空白")
    text = compact
    stripped = re.sub(TERMINAL_PUNCTUATION, "", text)
    if stripped != text:
        steps.append("移除终止标点")
    return stripped, steps


def _strip_answer_prefix(text: str) -> tuple[str, list[str]]:
    patterns = (
        r"^(?:最终答案|答案|答)[:：]?",
        r"^(?:所以|因此|故)",
        r"^(?:解为|结果为|结果是|等于|为)",
    )
    steps: list[str] = []
    result = text
    for pattern in patterns:
        updated = re.sub(pattern, "", result, flags=re.IGNORECASE)
        if updated != result:
            steps.append("移除有限答案前缀")
            result = updated
    return result, steps


def _fraction_from_text(text: str) -> tuple[Fraction | None, str | None, str | None]:
    if len(text) > MAX_VALUE_LENGTH:
        return None, None, "答案超过 120 个字符。"
    if re.search(r"(?i)nan|inf(?:inity)?", text):
        return None, None, "不接受非有限数。"
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\d+/[+-]?\d+)", text):
        return None, None, "只支持整数、有限小数或单个分数。"
    try:
        if "/" in text:
            numerator, denominator = text.split("/", 1)
            value = Fraction(int(numerator), int(denominator))
            return value, "fraction", None
        if "." in text:
            decimal = Decimal(text)
            if not decimal.is_finite():
                return None, None, "不接受非有限数。"
            return Fraction(decimal), "decimal", None
        return Fraction(int(text), 1), "integer", None
    except (ValueError, ZeroDivisionError, InvalidOperation):
        return None, None, "数值格式无效或分母为零。"


def canonicalize_numeric(value: str, domain: str) -> tuple[CanonicalMathValue, str | None]:
    normalized, steps = normalize_surface_v4(value)
    normalized, prefix_steps = _strip_answer_prefix(normalized)
    steps.extend(prefix_steps)
    number, surface_kind, error = _fraction_from_text(normalized)
    if number is None:
        return CanonicalMathValue(
            "rejected", domain, value, normalized,
            normalization_steps=tuple(steps), rejection_reason=error,
        ), surface_kind
    decimal_text: str | None = None
    denominator = number.denominator
    reduced = denominator
    for factor in (2, 5):
        while reduced % factor == 0:
            reduced //= factor
    if reduced == 1:
        decimal_text = format(Decimal(number.numerator) / Decimal(number.denominator), "f")
        if "." in decimal_text:
            decimal_text = decimal_text.rstrip("0").rstrip(".")
    fraction_text = str(number.numerator) if denominator == 1 else f"{number.numerator}/{denominator}"
    return CanonicalMathValue(
        "parsed", domain, value, normalized, exact_fraction=fraction_text,
        exact_decimal=decimal_text, normalization_steps=tuple(steps),
    ), surface_kind


def canonicalize_equation(value: str, allowed_variables: list[str]) -> CanonicalMathValue:
    normalized, steps = normalize_surface_v4(value)
    normalized, prefix_steps = _strip_answer_prefix(normalized)
    steps.extend(prefix_steps)
    match = re.fullmatch(r"(?:(?P<var>[A-Za-z]\w*)=)?(?P<number>[+-]?(?:\d+(?:\.\d+)?|\d+/[+-]?\d+))", normalized)
    if not match:
        return CanonicalMathValue(
            "rejected", "equation_solution", value, normalized,
            normalization_steps=tuple(steps), rejection_reason="只支持一个已声明变量的单个数值解。",
        )
    variable = match.group("var") or (allowed_variables[0] if len(allowed_variables) == 1 else None)
    if variable is None or variable not in allowed_variables:
        return CanonicalMathValue(
            "rejected", "equation_solution", value, normalized, variable=variable,
            normalization_steps=tuple(steps), rejection_reason="答案使用了未声明变量。",
        )
    number, _ = canonicalize_numeric(match.group("number"), "rational")
    if number.status != "parsed":
        return CanonicalMathValue(
            "rejected", "equation_solution", value, normalized, variable=variable,
            normalization_steps=tuple(steps), rejection_reason=number.rejection_reason,
        )
    return CanonicalMathValue(
        "parsed", "equation_solution", value, normalized,
        exact_fraction=number.exact_fraction, exact_decimal=number.exact_decimal,
        variable=variable, normalization_steps=tuple(steps),
    )


def canonicalize_boolean(value: str) -> CanonicalMathValue:
    normalized, steps = normalize_surface_v4(value)
    normalized = normalized.lower()
    mapping = {
        "true": "true", "yes": "true", "是": "true", "成立": "true", "正确": "true",
        "false": "false", "no": "false", "否": "false", "不成立": "false", "错误": "false",
    }
    result = mapping.get(normalized)
    return CanonicalMathValue(
        "parsed" if result else "rejected", "boolean", value, normalized,
        symbolic_text=result, normalization_steps=tuple(steps),
        rejection_reason=None if result else "布尔答案不在预注册有限集合中。",
    )


def _concept_text(payload: Mapping[str, Any]) -> str:
    return "；".join(
        str(payload.get(field, "")) for field in ("answer_value", "short_answer", "explanation")
    )


def _normalized_phrase(value: str) -> str:
    return re.sub(r"[\s，。；、,.;:：!?！？]", "", unicodedata.normalize("NFKC", value).lower())


def _negation_before(text: str, start: int, window: int, form: str) -> bool:
    if any(token in form for token in NEGATION_TOKENS):
        return False
    before = text[max(0, start - window):start]
    return any(token in before for token in NEGATION_TOKENS)


def _concept_evaluation(
    task: Mapping[str, Any], payload: Mapping[str, Any], grammar: Mapping[str, Any]
) -> tuple[AutomaticStatus, bool | None, dict[str, list[str]], str]:
    text = _normalized_phrase(_concept_text(payload))
    matched: list[str] = []
    missing: list[str] = []
    negated: list[str] = []
    ambiguous: list[str] = []
    for concept in grammar["required_concepts"]:
        concept_id = concept["concept_id"]
        hits: list[tuple[int, str]] = []
        for raw_form in concept["accepted_forms"]:
            form = _normalized_phrase(raw_form)
            start = text.find(form)
            if start >= 0:
                hits.append((start, form))
        if not hits:
            missing.append(concept_id)
            continue
        positive = [hit for hit in hits if not _negation_before(text, hit[0], grammar["negation_window"], hit[1])]
        if positive:
            matched.append(concept_id)
        else:
            negated.append(concept_id)
            ambiguous.append(concept_id)
    forbidden: list[str] = []
    for claim in grammar["forbidden_claims"]:
        if any(_normalized_phrase(form) in text for form in claim["forms"]):
            forbidden.append(claim["claim_id"])
    conflicts = sorted(set(matched) & set(negated))
    evidence = {
        "matched": matched, "missing": missing, "forbidden": forbidden,
        "negated": negated, "conflicts": conflicts, "ambiguous": ambiguous,
    }
    if forbidden or conflicts:
        return "failed", False, evidence, "concept_grammar_forbidden_or_conflict"
    if task["task_type"] == "explanation":
        return "needs_review", None, evidence, "concept_grammar_explanation_requires_review"
    if not missing and not ambiguous:
        return "passed", True, evidence, "concept_grammar_all_required"
    return "needs_review", None, evidence, "concept_grammar_abstained"


def _base_result(
    *, structure_passed: bool, task: Mapping[str, Any], payload: Mapping[str, Any] | None,
    status: AutomaticStatus, passed: bool | None, canonical: CanonicalMathValue | None,
    bridge: bool, method: str, evidence: dict[str, list[str]] | None = None,
) -> EvaluationV4Result:
    confidence = payload.get("confidence") if payload else None
    model_review = bool(payload.get("needs_review")) if payload else False
    details = evidence or {"matched": [], "missing": [], "forbidden": [], "negated": [], "conflicts": [], "ambiguous": []}
    return EvaluationV4Result(
        structure_passed=structure_passed, typed_answer_passed=passed,
        automatic_status=status, automatic_decision_made=passed is not None,
        canonicalization_status=canonical.status if canonical else "not_checked",
        canonical_value=canonical.to_dict() if canonical else None,
        comparison_domain=str(task.get("comparison_domain", "unknown")),
        cross_representation_bridge_used=bridge,
        normalization_steps=list(canonical.normalization_steps) if canonical else [],
        verification_method=method,
        matched_required_concepts=details["matched"],
        missing_required_concepts=details["missing"],
        matched_forbidden_claims=details["forbidden"],
        negated_concept_mentions=details["negated"],
        conflicting_claims=details["conflicts"], ambiguous_mentions=details["ambiguous"],
        high_confidence_failure=confidence == "high" and status == "failed",
        needs_review=model_review or status == "needs_review",
    )


def evaluate_typed_answer_v4(
    task: Mapping[str, Any], payload: Mapping[str, Any] | None, *,
    structure_passed: bool, grammars: Mapping[str, Mapping[str, Any]],
) -> EvaluationV4Result:
    if not structure_passed or payload is None:
        return _base_result(
            structure_passed=False, task=task, payload=payload, status="not_checked",
            passed=None, canonical=None, bridge=False, method="structure_failed",
        )
    candidate = str(payload.get("answer_value", ""))
    reference = str(task["reference_value"])
    policy = task["numeric_equivalence_policy"]
    domain = task["comparison_domain"]
    if policy == "concept_grammar":
        grammar = grammars[task["concept_grammar_id"]]
        status, passed, evidence, method = _concept_evaluation(task, payload, grammar)
        return _base_result(
            structure_passed=True, task=task, payload=payload, status=status, passed=passed,
            canonical=None, bridge=False, method=method, evidence=evidence,
        )
    if policy in {"exact_rational", "exact_decimal", "exact_rational_bridge", "bounded_decimal_tolerance"}:
        left, left_kind = canonicalize_numeric(candidate, domain)
        right, right_kind = canonicalize_numeric(reference, domain)
        if left.status != "parsed" or right.status != "parsed":
            return _base_result(
                structure_passed=True, task=task, payload=payload, status="needs_review",
                passed=None, canonical=left, bridge=False, method="numeric_parse_rejected",
            )
        bridge = policy == "exact_rational_bridge" and left_kind != right_kind
        if policy == "exact_decimal":
            equivalent = left.exact_decimal == right.exact_decimal and left.exact_decimal is not None
            method = "decimal_exact"
        elif policy == "bounded_decimal_tolerance":
            tolerance = Decimal(str(task["absolute_tolerance"]))
            equivalent = abs(Decimal(left.exact_decimal or "NaN") - Decimal(right.exact_decimal or "NaN")) <= tolerance
            method = "decimal_bounded_tolerance"
        else:
            equivalent = left.exact_fraction == right.exact_fraction
            method = "fraction_from_decimal_exact" if bridge else "fraction_exact"
        return _base_result(
            structure_passed=True, task=task, payload=payload,
            status="passed" if equivalent else "failed", passed=equivalent,
            canonical=left, bridge=bridge, method=method,
        )
    if policy == "equation_solution":
        left = canonicalize_equation(candidate, list(task["allowed_variables"]))
        right = canonicalize_equation(reference, list(task["allowed_variables"]))
        if left.status != "parsed" or right.status != "parsed":
            status: AutomaticStatus = "failed" if left.rejection_reason == "答案使用了未声明变量。" else "needs_review"
            return _base_result(
                structure_passed=True, task=task, payload=payload, status=status,
                passed=False if status == "failed" else None, canonical=left,
                bridge=False, method="equation_solution_rejected",
            )
        equivalent = left.variable == right.variable and left.exact_fraction == right.exact_fraction
        return _base_result(
            structure_passed=True, task=task, payload=payload,
            status="passed" if equivalent else "failed", passed=equivalent,
            canonical=left, bridge=False, method="equation_solution_exact",
        )
    if policy == "symbolic_equivalence":
        check = check_symbolic_equivalence(candidate, reference, allowed_symbols=task["allowed_variables"], timeout_ms=250)
        normalized, steps = normalize_surface_v4(candidate)
        canonical = CanonicalMathValue(
            "parsed" if check.status in {"equivalent", "not_equivalent"} else "rejected",
            "symbolic_expression", candidate, normalized, symbolic_text=check.candidate_expression,
            normalization_steps=tuple(steps), rejection_reason=None if check.status in {"equivalent", "not_equivalent"} else check.reason,
        )
        if check.status not in {"equivalent", "not_equivalent"}:
            return _base_result(
                structure_passed=True, task=task, payload=payload, status="needs_review",
                passed=None, canonical=canonical, bridge=False, method=f"symbolic_{check.status}",
            )
        equivalent = check.status == "equivalent"
        return _base_result(
            structure_passed=True, task=task, payload=payload,
            status="passed" if equivalent else "failed", passed=equivalent,
            canonical=canonical, bridge=False, method="restricted_sympy",
        )
    if policy == "boolean":
        left = canonicalize_boolean(candidate)
        right = canonicalize_boolean(reference)
        if left.status != "parsed" or right.status != "parsed":
            return _base_result(
                structure_passed=True, task=task, payload=payload, status="needs_review",
                passed=None, canonical=left, bridge=False, method="boolean_rejected",
            )
        equivalent = left.symbolic_text == right.symbolic_text
        return _base_result(
            structure_passed=True, task=task, payload=payload,
            status="passed" if equivalent else "failed", passed=equivalent,
            canonical=left, bridge=False, method="boolean_finite_set",
        )
    return _base_result(
        structure_passed=True, task=task, payload=payload, status="needs_review",
        passed=None, canonical=None, bridge=False, method="unsupported_policy",
    )


def automatic_decision_coverage_v4(evaluations: list[Mapping[str, Any]]) -> dict[str, int | float]:
    structured = [item for item in evaluations if item.get("structure_passed")]
    decided = [item for item in structured if item.get("automatic_decision_made")]
    denominator = len(structured)
    return {
        "numerator": len(decided), "denominator": denominator,
        "ratio": len(decided) / denominator if denominator else 0.0,
    }

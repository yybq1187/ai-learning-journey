"""阶段三分层数学答案评测器。

评测器依次保留结构检查、表面规范化、数值或符号等价、概念证据与人工复核边界。
每条自动结论都返回使用的方法和证据；遇到超出规则能力的表达式时宁可标记为
``needs_review``，也不把无法判断包装成正确或错误。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Iterable, Literal

from symbolic_verification import check_symbolic_equivalence, normalize_math_text


AutomaticStatus = Literal["passed", "failed", "needs_review", "not_checked"]
SurfaceStatus = Literal[
    "exact", "normalizable", "numerically_equivalent", "symbolically_equivalent",
    "mismatch", "not_applicable",
]


@dataclass(frozen=True)
class EvaluationV2Result:
    """保存一条回答在各评测层的结论和证据。"""

    structure_passed: bool
    verification_method: str
    automatic_status: AutomaticStatus
    answer_passed: bool | None
    surface_status: SurfaceStatus
    candidate_normalized: str | None
    reference_normalized: str
    matched_concept_groups: list[str]
    missing_concept_groups: list[str]
    evidence: list[dict[str, Any]]
    needs_review: bool
    confidence: str | None
    high_confidence_failure: bool
    citation_present: bool
    citation_id_valid: bool | None
    error_types: list[str]
    scope_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_answer_text(value: str) -> str:
    """统一全半角、空白、答案前缀和句末标点，同时保留中文语义。"""
    text = normalize_math_text(value).casefold()
    text = re.sub(r"^(?:最终结果|结果)(?:为|是|等于|=)", "", text)
    return text


def _normalized_with_trace(value: str) -> tuple[str, list[str]]:
    """返回规范化结果及实际生效的步骤，供表面状态和报告复查。"""
    steps: list[str] = []
    current = value.strip()
    if current != value:
        steps.append("trim_outer_whitespace")
    replaced = current
    for source, target in {"²": "^2", "³": "^3", "×": "*", "·": "*", "÷": "/", "−": "-", "–": "-"}.items():
        replaced = replaced.replace(source, target)
    if replaced != current:
        steps.append("math_character_normalization")
    normalized = unicodedata.normalize("NFKC", replaced)
    if normalized != replaced:
        steps.append("unicode_nfkc")
    without_wrappers = normalized.replace("\\(", "").replace("\\)", "").replace("$", "")
    if without_wrappers != normalized:
        steps.append("remove_math_wrappers")
    compact = re.sub(r"\s+", "", without_wrappers).casefold()
    if compact != without_wrappers:
        steps.append("casefold_or_whitespace")
    without_prefix = re.sub(r"^(?:最终答案|答案|答)[:：]", "", compact, flags=re.IGNORECASE)
    without_prefix = re.sub(r"^(?:最终结果|结果)(?:为|是|等于|=)", "", without_prefix)
    if without_prefix != compact:
        steps.append("remove_answer_prefix")
    final = re.sub(r"[。.!！?？;；,，]+$", "", without_prefix)
    if final != without_prefix:
        steps.append("remove_terminal_punctuation")
    return final, steps


def _payload_text(payload: dict[str, Any]) -> str:
    """合并模型可解释字段，供概念组匹配，并跳过引用中的教材原文。"""
    parts: list[str] = []
    for field in ("final_answer", "solution_outline", "knowledge_points"):
        value = payload.get(field)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            parts.extend(item for item in value if isinstance(item, str))
    return "\n".join(parts)


def _short_evidence(text: str, match: str, radius: int = 24) -> str:
    """截取命中词附近的短证据，避免报告只给布尔值。"""
    index = text.find(match)
    if index < 0:
        return ""
    start = max(0, index - radius)
    end = min(len(text), index + len(match) + radius)
    return text[start:end].replace("\n", " ")


def parse_safe_number(value: str) -> Fraction | Decimal | None:
    """只解析整数、有限小数和单层分数，不调用 eval。"""
    text = normalize_answer_text(value)
    text = re.sub(r"^(?:平均数|均值|迹|概率)(?:为|是|等于|=)", "", text)
    if "=" in text:
        left, right = text.split("=", 1)
        if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", left) or re.search(r"[\u4e00-\u9fff]", left):
            text = right
    # 只允许一个用 LaTeX \( ... \) 包裹的短推导；若存在多组展示数学环境或普通
    # 长句，就不猜测“最后出现的数字”。这样既能处理阶段二公开答案，又避免从解释
    # 段落中随意抽取结果。
    latex_match = re.fullmatch(r"\\\(([^\\]+)\\\)", text)
    if latex_match:
        text = latex_match.group(1)
    if "=" in text:
        candidate_tail = text.rsplit("=", 1)[1]
        candidate_tail = re.sub(r"\\approx.*$", "", candidate_tail)
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+|\d+/[+-]?\d+)", candidate_tail):
            text = candidate_tail
    if re.fullmatch(r"[+-]?\d+", text):
        return Fraction(int(text), 1)
    fraction_match = re.fullmatch(r"([+-]?\d+)/([+-]?\d+)", text)
    if fraction_match:
        denominator = int(fraction_match.group(2))
        if denominator == 0:
            return None
        return Fraction(int(fraction_match.group(1)), denominator)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)", text):
        try:
            return Decimal(text)
        except InvalidOperation:
            return None
    return None


def _numbers_equal(left: Fraction | Decimal, right: Fraction | Decimal, tolerance: Decimal) -> bool:
    """把有限小数精确转成分数，再按任务给定容差比较。"""
    left_fraction = left if isinstance(left, Fraction) else Fraction(left)
    right_fraction = right if isinstance(right, Fraction) else Fraction(right)
    return abs(left_fraction - right_fraction) <= Fraction(tolerance)


def _citation_state(payload: dict[str, Any], allowed_source_ids: Iterable[str]) -> tuple[bool, bool | None, bool]:
    citations = payload.get("citations")
    if not isinstance(citations, list):
        return False, None, False
    allowed = set(allowed_source_ids)
    ids: list[str] = []
    malformed = False
    for item in citations:
        if not isinstance(item, dict) or not isinstance(item.get("source_id"), str):
            malformed = True
        else:
            ids.append(item["source_id"])
    unknown = any(source_id not in allowed for source_id in ids)
    return bool(citations), not malformed and not unknown, unknown


def _evaluate_concepts(
    text: str,
    groups: list[dict[str, Any]],
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """每个概念组命中任一同义表达即可，并返回真实命中片段。"""
    normalized_text = unicodedata.normalize("NFKC", text).casefold()
    compact_text = re.sub(r"\s+", "", normalized_text)
    matched: list[str] = []
    missing: list[str] = []
    evidence: list[dict[str, Any]] = []
    for group in groups:
        group_id = str(group["group_id"])
        alternatives = [unicodedata.normalize("NFKC", item).casefold() for item in group["alternatives"]]
        hit = next((item for item in alternatives if re.sub(r"\s+", "", item) in compact_text), None)
        if hit is None:
            missing.append(group_id)
            evidence.append({"layer": "concept", "group_id": group_id, "status": "missing"})
        else:
            matched.append(group_id)
            evidence.append({
                "layer": "concept",
                "group_id": group_id,
                "status": "matched",
                "matched_form": hit,
                "snippet": _short_evidence(normalized_text, hit),
            })
    return matched, missing, evidence


def evaluate_payload_v2(
    task: dict[str, Any],
    payload: dict[str, Any] | None,
    *,
    structure_passed: bool,
    variant: str = "baseline",
    allowed_source_ids: Iterable[str] = (),
) -> EvaluationV2Result:
    """按任务声明的验证方法评测回答，并显式保留无法自动判断的状态。"""
    verification = task["verification"]
    method = verification["method"]
    reference = str(verification["reference_answer"])
    reference_normalized = normalize_answer_text(reference)
    candidate = payload.get("final_answer") if payload and isinstance(payload.get("final_answer"), str) else None
    confidence = payload.get("confidence") if payload and isinstance(payload.get("confidence"), str) else None
    citation_present, citation_id_valid, citation_unknown = _citation_state(payload or {}, allowed_source_ids)
    errors: list[str] = []
    evidence: list[dict[str, Any]] = []
    matched_groups: list[str] = []
    missing_groups: list[str] = []
    status: AutomaticStatus = "not_checked"
    surface: SurfaceStatus = "not_applicable"
    needs_review = not structure_passed

    if not structure_passed or candidate is None or not candidate.strip():
        errors.append("structure_or_answer_missing")
    else:
        candidate_normalized, normalization_steps = _normalized_with_trace(candidate)
        reference_normalized, _ = _normalized_with_trace(reference)
        if candidate == reference:
            surface = "exact"
        elif candidate_normalized == reference_normalized and normalization_steps:
            surface = "normalizable"

        if method == "exact":
            allowed = [reference, *verification.get("allowed_equivalent_forms", [])]
            normalized_allowed = {normalize_answer_text(item) for item in allowed}
            passed = candidate_normalized in normalized_allowed
            status = "passed" if passed else "failed"
            surface = surface if passed else "mismatch"
            evidence.append({
                "layer": "exact",
                "candidate": candidate_normalized,
                "allowed": sorted(normalized_allowed),
                "normalization_steps": normalization_steps,
            })
        elif method == "numeric":
            candidate_number = parse_safe_number(candidate)
            reference_number = parse_safe_number(reference)
            if candidate_number is None or reference_number is None:
                status = "needs_review"
                needs_review = True
                surface = "mismatch"
                errors.append("numeric_parse_unsupported")
                evidence.append({"layer": "numeric", "status": "unsupported"})
            else:
                tolerance = Decimal(str(verification.get("tolerance", "0")))
                passed = _numbers_equal(candidate_number, reference_number, tolerance)
                status = "passed" if passed else "failed"
                if passed and surface not in {"exact", "normalizable"}:
                    surface = "numerically_equivalent"
                elif not passed:
                    surface = "mismatch"
                evidence.append({
                    "layer": "numeric",
                    "candidate": str(candidate_number),
                    "reference": str(reference_number),
                    "tolerance": str(tolerance),
                    "normalization_steps": normalization_steps,
                })
        elif method == "symbolic":
            check = check_symbolic_equivalence(
                candidate,
                reference,
                allowed_symbols=verification.get("allowed_symbols", ["x"]),
            )
            evidence.append({"layer": "symbolic", "normalization_steps": normalization_steps, **check.to_dict()})
            if check.status == "equivalent":
                status = "passed"
                if surface not in {"exact", "normalizable"}:
                    surface = "symbolically_equivalent"
            elif check.status == "not_equivalent":
                status = "failed"
                surface = "mismatch"
            else:
                status = "needs_review"
                surface = "mismatch"
                needs_review = True
                errors.append(f"symbolic_{check.status}")
        elif method in {"concept", "review"}:
            matched_groups, missing_groups, concept_evidence = _evaluate_concepts(
                _payload_text(payload), verification.get("concept_groups", [])
            )
            evidence.extend(concept_evidence)
            if missing_groups:
                status = "failed" if method == "concept" else "needs_review"
                errors.append("concept_group_missing")
            else:
                status = "passed" if method == "concept" else "needs_review"
            if method == "review":
                needs_review = True
                errors.append("explanation_not_manually_reviewed")
        else:
            status = "needs_review"
            needs_review = True
            errors.append("unknown_verification_method")

    if variant == "retrieval" and not citation_present:
        errors.append("citation_missing")
    if citation_unknown:
        errors.append("citation_unknown")
    high_confidence_failure = confidence == "high" and status == "failed"
    if high_confidence_failure:
        errors.append("high_confidence_automatic_failure")

    answer_passed = True if status == "passed" else False if status == "failed" else None
    return EvaluationV2Result(
        structure_passed=structure_passed,
        verification_method=method,
        automatic_status=status,
        answer_passed=answer_passed,
        surface_status=surface,
        candidate_normalized=normalize_answer_text(candidate) if candidate else None,
        reference_normalized=reference_normalized,
        matched_concept_groups=matched_groups,
        missing_concept_groups=missing_groups,
        evidence=evidence,
        needs_review=needs_review,
        confidence=confidence,
        high_confidence_failure=high_confidence_failure,
        citation_present=citation_present,
        citation_id_valid=citation_id_valid,
        error_types=errors,
        scope_note="符号与概念规则只覆盖声明的有限范围；解释和证明仍需人工数学复核。",
    )

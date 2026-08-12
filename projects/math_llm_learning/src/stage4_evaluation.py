"""阶段四短答案、引用和工具一致性的分层评测。

我复用阶段三已经校准的数学规则，但只把 v2 的 ``short_answer`` 映射为候选答案；
概念匹配还可以读取简短 explanation 和 knowledge_points。引用存在、来源是否已知、
是否来自本次 Top-3、是否属于预登记相关来源以及工具一致性分别报告。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from evaluation_v2 import evaluate_payload_v2
from structured_output_v2 import VariantV2


@dataclass(frozen=True)
class Stage4Evaluation:
    structure_passed: bool
    short_answer_passed: bool | None
    automatic_status: str
    surface_status: str
    verification_method: str
    matched_concept_groups: list[str]
    missing_concept_groups: list[str]
    evidence: list[dict[str, Any]]
    confidence: str | None
    needs_review: bool
    high_confidence_failure: bool
    citation_present: bool
    citation_known: bool | None
    citation_retrieved: bool | None
    citation_expected_relevant: bool | None
    cited_source_ids: list[str]
    tool_execution_passed: bool | None
    tool_answer_consistent: bool | None
    tool_evidence_id_valid: bool | None
    explanation_review_status: str
    error_types: list[str]
    scope_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _legacy_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """只为调用已校准数学规则构造内存映射，不改变公开 v2 响应。"""
    if payload is None:
        return None
    citations = payload.get("citations")
    legacy_citations = [
        {"source_id": source_id, "claim": "阶段四 v2 只记录来源 ID。"}
        for source_id in citations
        if isinstance(source_id, str)
    ] if isinstance(citations, list) else citations
    return {
        "final_answer": payload.get("short_answer"),
        "solution_outline": [payload["explanation"]] if isinstance(payload.get("explanation"), str) else [],
        "knowledge_points": payload.get("knowledge_points"),
        "confidence": payload.get("confidence"),
        "needs_review": payload.get("needs_review"),
        "citations": legacy_citations,
    }


def _citation_checks(
    payload: dict[str, Any] | None,
    *,
    variant: VariantV2,
    known_source_ids: set[str],
    retrieved_source_ids: set[str],
    expected_source_ids: set[str],
) -> tuple[bool, bool | None, bool | None, bool | None, list[str], list[str]]:
    citations = payload.get("citations") if payload else None
    cited = [item for item in citations if isinstance(item, str)] if isinstance(citations, list) else []
    present = bool(cited)
    if variant == "baseline_v2":
        return present, not present, not present, None, cited, (["citation_unexpected"] if present else [])
    known = bool(cited) and all(item in known_source_ids for item in cited)
    retrieved = bool(cited) and all(item in retrieved_source_ids for item in cited)
    expected = bool(cited) and any(item in expected_source_ids for item in cited)
    errors: list[str] = []
    if not present:
        errors.append("citation_missing")
    if present and not known:
        errors.append("citation_unknown")
    if present and not retrieved:
        errors.append("citation_not_retrieved")
    if present and not expected:
        errors.append("citation_not_expected_relevant")
    return present, known, retrieved, expected, cited, errors


def _tool_checks(
    task: dict[str, Any],
    payload: dict[str, Any] | None,
    variant: VariantV2,
    tool_evidence: dict[str, Any] | None,
) -> tuple[bool | None, bool | None, bool | None, list[str], list[dict[str, Any]]]:
    if variant != "retrieval_tool_v2":
        return None, None, None, [], []
    if tool_evidence is None:
        return False, None, False, ["tool_evidence_missing"], []
    execution_passed = tool_evidence.get("status") == "success"
    evidence_id = tool_evidence.get("evidence_id")
    referenced = payload.get("tool_evidence_ids") if payload else None
    evidence_id_valid = (
        isinstance(referenced, list) and referenced == [evidence_id]
    )
    errors: list[str] = []
    if not execution_passed:
        errors.append("tool_execution_failed")
    if not evidence_id_valid:
        errors.append("tool_evidence_id_invalid")
    if not execution_passed or not payload or not isinstance(payload.get("short_answer"), str):
        return execution_passed, None, evidence_id_valid, errors, []

    tool_task = deepcopy(task)
    tool_task["verification"]["reference_answer"] = str(tool_evidence["result_value"])
    tool_eval = evaluate_payload_v2(
        tool_task,
        _legacy_payload(payload),
        structure_passed=True,
        variant="baseline",
    )
    consistent = tool_eval.answer_passed is True
    if not consistent:
        errors.append("tool_answer_mismatch")
    evidence = [{
        "layer": "tool_consistency",
        "evidence_id": evidence_id,
        "tool_result": tool_evidence.get("result_value"),
        "automatic_status": tool_eval.automatic_status,
        "surface_status": tool_eval.surface_status,
    }]
    return execution_passed, consistent, evidence_id_valid, errors, evidence


def evaluate_stage4_payload(
    task: dict[str, Any],
    payload: dict[str, Any] | None,
    *,
    structure_passed: bool,
    variant: VariantV2,
    known_source_ids: Iterable[str],
    retrieved_source_ids: Iterable[str] = (),
    expected_source_ids: Iterable[str] = (),
    tool_evidence: dict[str, Any] | None = None,
) -> Stage4Evaluation:
    """执行互不替代的结构、答案、引用和工具证据检查。"""
    legacy = _legacy_payload(payload)
    base = evaluate_payload_v2(
        task,
        legacy,
        structure_passed=structure_passed,
        variant="retrieval" if variant != "baseline_v2" else "baseline",
        allowed_source_ids=retrieved_source_ids,
    )
    citation = _citation_checks(
        payload,
        variant=variant,
        known_source_ids=set(known_source_ids),
        retrieved_source_ids=set(retrieved_source_ids),
        expected_source_ids=set(expected_source_ids),
    )
    tool = _tool_checks(task, payload, variant, tool_evidence)
    error_types = list(dict.fromkeys([*base.error_types, *citation[5], *tool[3]]))
    return Stage4Evaluation(
        structure_passed=structure_passed,
        short_answer_passed=base.answer_passed,
        automatic_status=base.automatic_status,
        surface_status=base.surface_status,
        verification_method=base.verification_method,
        matched_concept_groups=base.matched_concept_groups,
        missing_concept_groups=base.missing_concept_groups,
        evidence=[*base.evidence, *tool[4]],
        confidence=base.confidence,
        needs_review=base.needs_review,
        high_confidence_failure=base.high_confidence_failure,
        citation_present=citation[0],
        citation_known=citation[1],
        citation_retrieved=citation[2],
        citation_expected_relevant=citation[3],
        cited_source_ids=citation[4],
        tool_execution_passed=tool[0],
        tool_answer_consistent=tool[1],
        tool_evidence_id_valid=tool[2],
        explanation_review_status="not_manually_reviewed",
        error_types=error_types,
        scope_note=(
            "自动规则只检查短答案、有限概念表达、引用 ID 与工具结果；"
            "explanation 未经人工数学复核。"
        ),
    )

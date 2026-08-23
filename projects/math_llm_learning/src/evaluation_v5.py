"""阶段七选择题、引用链与置信度评测。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt
from random import Random
from typing import Any


@dataclass(frozen=True)
class EvaluationV5:
    structure_passed: bool
    selected_option_valid: bool
    answer_choice_passed: bool
    answer_value_option_consistent: bool
    automatic_decision_made: bool
    confidence_percent: int | None
    needs_review: bool | None
    high_confidence_failure: bool
    citation_present: bool
    citation_source_known: bool
    citation_source_retrieved: bool
    citation_unit_known: bool
    citation_unit_provided: bool
    citation_claim_known: bool
    citation_claim_supported_by_unit: bool
    citation_claim_expected_for_task: bool
    expected_claim_coverage: float
    explanation_review_status: str = "not_manually_reviewed"

    def to_dict(self) -> dict[str, Any]: return asdict(self)


def evaluate_answer_v5(task: dict[str, Any], answer: dict[str, Any] | None, *, structure_passed: bool,
                       retrieved_source_ids: list[str], provided_units: dict[str, dict[str, Any]],
                       all_source_ids: set[str], all_units: dict[str, dict[str, Any]],
                       all_claim_ids: set[str], contract: dict[str, Any]) -> EvaluationV5:
    if not structure_passed or answer is None:
        return EvaluationV5(False, False, False, False, False, None, None, False,
                            False, True, True, True, True, True, True, True, 0.0)
    option = answer["selected_option"]
    valid = option in {chr(65 + i) for i in range(len(task["options"]))}
    passed = valid and option == task["correct_option"]
    option_text = task["options"][ord(option) - 65] if valid else ""
    normalized_value = " ".join(answer["answer_value"].strip().lower().split())
    consistent = normalized_value in {option.lower(), option_text.strip().lower()} or option_text.strip().lower() in normalized_value
    citations = answer["citations"]
    source_known = all(c.get("source_id") in all_source_ids for c in citations)
    source_retrieved = all(c.get("source_id") in retrieved_source_ids for c in citations)
    unit_known = all(c.get("evidence_unit_id") in all_units for c in citations)
    unit_provided = all(c.get("evidence_unit_id") in provided_units for c in citations)
    claims = {claim for citation in citations for claim in citation.get("claim_ids", [])}
    claim_known = claims.issubset(all_claim_ids)
    supported = all(
        set(c.get("claim_ids", [])).issubset(set(all_units.get(c.get("evidence_unit_id"), {}).get("supported_claim_ids", [])))
        for c in citations
    )
    expected = set(contract["acceptable_support_claim_ids"])
    expected_match = claims.issubset(expected) if claims else False
    coverage = len(claims & expected) / len(expected) if expected else 1.0
    confidence = answer["confidence_percent"]
    return EvaluationV5(True, valid, passed, consistent, True, confidence, answer["needs_review"],
                        confidence >= 81 and not passed, bool(citations), source_known, source_retrieved,
                        unit_known, unit_provided, claim_known, supported, expected_match, coverage)


def brier_score(rows: list[dict[str, Any]]) -> float | None:
    usable = [row for row in rows if row.get("automatic_decision_made") and row.get("confidence_percent") is not None]
    if not usable: return None
    return sum(((row["confidence_percent"] / 100) - int(row["answer_choice_passed"])) ** 2 for row in usable) / len(usable)


def expected_calibration_error(rows: list[dict[str, Any]]) -> float | None:
    usable = [row for row in rows if row.get("automatic_decision_made") and row.get("confidence_percent") is not None]
    if not usable: return None
    bounds = [(0, 20), (21, 40), (41, 60), (61, 80), (81, 100)]
    total = 0.0
    for low, high in bounds:
        bucket = [row for row in usable if low <= row["confidence_percent"] <= high]
        if bucket:
            confidence = sum(row["confidence_percent"] / 100 for row in bucket) / len(bucket)
            accuracy = sum(row["answer_choice_passed"] for row in bucket) / len(bucket)
            total += len(bucket) / len(usable) * abs(confidence - accuracy)
    return total


def paired_bootstrap_accuracy(a: list[bool], b: list[bool], *, seed: int = 707, samples: int = 5000) -> dict[str, float]:
    if len(a) != len(b) or not a: raise ValueError("配对样本必须非空且等长。")
    rng = Random(seed); n = len(a)
    observed = sum(int(y) - int(x) for x, y in zip(a, b)) / n
    values = []
    for _ in range(samples):
        indexes = [rng.randrange(n) for _ in range(n)]
        values.append(sum(int(b[i]) - int(a[i]) for i in indexes) / n)
    values.sort()
    return {"difference": observed, "ci_low": values[int(.025 * samples)], "ci_high": values[min(samples - 1, int(.975 * samples))]}


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, float | int]:
    n01 = sum((not x) and y for x, y in zip(a, b)); n10 = sum(x and (not y) for x, y in zip(a, b))
    n = n01 + n10
    if n == 0: return {"n01": 0, "n10": 0, "p_value": 1.0}
    from math import comb
    tail = sum(comb(n, k) for k in range(0, min(n01, n10) + 1)) / (2 ** n)
    return {"n01": n01, "n10": n10, "p_value": min(1.0, 2 * tail)}

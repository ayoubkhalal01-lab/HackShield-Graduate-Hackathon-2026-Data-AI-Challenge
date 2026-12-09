"""Blind referee reading ONLY a validated EvidenceStore (never raw claim files).

Payout rule (Clause C-05):
- When a covered claim is accepted for automatic processing, the eligible payout is:
  max(0.0, estimate_amount_eur - deductible_eur).
"""

from dataclasses import dataclass
from typing import Literal

from vericlaim.schemas import (
    ArbitrationDecision,
    DecisionCitation,
    ErrorCode,
    EvidenceItem,
    EvidenceStore,
)
from vericlaim.validation import validate_decision_citations


@dataclass(frozen=True)
class RefereeResult:
    """Complete arbitration output aligned with expected-results.json and letter generation."""

    claim_id: str
    coverage_decision: Literal["covered", "not_covered", "undetermined"]
    route: Literal["automatic", "human_review", "fraud_review"]
    fraud_risk: Literal["low", "unknown", "high"]
    required_citations: tuple[str, ...]
    eligible_payout_eur: float | None
    decision: ArbitrationDecision
    letter: str


def _find_by_source(store: EvidenceStore, source_type: str) -> list[EvidenceItem]:
    return [ev for ev in store.evidences if ev.source_type == source_type]


def _build_letter(
    claim_id: str,
    coverage_decision: str,
    route: str,
    eligible_payout_eur: float | None,
    clauses: tuple[str, ...],
    rationale: str,
) -> str:
    clause_str = ", ".join(clauses) if clauses else "aucune"
    if route == "automatic" and coverage_decision == "covered":
        payout_line = f"Montant net indemnise apres franchise : {eligible_payout_eur:.2f} EUR."
        return (
            f"Objet : Decision d'acceptation - Dossier {claim_id}\n\n"
            f"Votre sinistre est couvert (clauses citees : {clause_str}).\n"
            f"{payout_line}\n"
            f"Justification : {rationale}"
        )
    if route == "automatic" and coverage_decision == "not_covered":
        return (
            f"Objet : Decision de refus de garantie - Dossier {claim_id}\n\n"
            f"Votre sinistre ne peut pas etre pris en charge (clauses citees : {clause_str}).\n"
            f"Justification : {rationale}"
        )
    if route == "fraud_review":
        return (
            f"Objet : Mise en verification approfondie - Dossier {claim_id}\n\n"
            f"Votre dossier necessite une revue fraude (clauses citees : {clause_str}).\n"
            f"Justification : {rationale}"
        )
    return (
        f"Objet : Demande de pieces / Revue humaine - Dossier {claim_id}\n\n"
        f"Votre dossier est oriente vers une revue humaine (clauses citees : {clause_str}).\n"
        f"Justification : {rationale}"
    )


def arbitrate_blind(store: EvidenceStore) -> RefereeResult:
    """Arbitrate a claim strictly from its validated EvidenceStore without raw file access."""
    form_items = _find_by_source(store, "form")
    pdf_items = _find_by_source(store, "pdf")
    contract_items = _find_by_source(store, "contract")

    incident_type = "collision"
    for item in form_items:
        if "incident_type" in item.attributes:
            incident_type = str(item.attributes["incident_type"])
            break

    policy_item = next(
        (item for item in contract_items if item.evidence_id == "ev-contract-policy-status"),
        None,
    )
    has_collision = bool(policy_item and policy_item.attributes.get("has_collision_coverage"))
    in_dates = bool(policy_item and policy_item.attributes.get("within_effective_dates", True))
    deductible = float(policy_item.attributes.get("deductible_eur", 0.0)) if policy_item else 0.0

    clause_items = [item for item in contract_items if "clause_id" in item.attributes]
    clause_ids = tuple(str(item.attributes["clause_id"]) for item in clause_items)
    clause_ev_ids = [item.evidence_id for item in clause_items]

    eligible_payout_eur: float | None = None
    error_state: ErrorCode | None = None

    if policy_item is None:
        coverage_decision: Literal["covered", "not_covered", "undetermined"] = "undetermined"
        route: Literal["automatic", "human_review", "fraud_review"] = "human_review"
        fraud_risk: Literal["low", "unknown", "high"] = "unknown"
        arb_decision: Literal["approve", "reject", "needs_human_review"] = "needs_human_review"
        error_state = ErrorCode.NEEDS_HUMAN_REVIEW
        rationale = "Informations de police absentes de l'EvidenceStore : revue humaine requise."
        cited_ids = [ev.evidence_id for ev in form_items[:1]] + clause_ev_ids
    elif incident_type == "mechanical_failure" or not has_collision:
        coverage_decision = "not_covered"
        route = "automatic"
        fraud_risk = "low"
        arb_decision = "reject"
        rationale = "Panne mecanique ou garantie collision absente (Clause C-02)."
        cited_ids = [ev.evidence_id for ev in form_items[:1]] + clause_ev_ids
    elif store.consistency.status == "inconsistent" or store.fraud.score >= 0.50:
        coverage_decision = "undetermined"
        route = "fraud_review"
        fraud_risk = "high"
        arb_decision = "needs_human_review"
        error_state = ErrorCode.NEEDS_HUMAN_REVIEW
        rationale = "Contradictions materielles detectees entre declaration et devis (Clauses C-01, C-04)."
        cited_ids = [ev.evidence_id for ev in form_items] + [ev.evidence_id for ev in pdf_items] + clause_ev_ids
    elif not pdf_items or store.consistency.status == "ambiguous" or not in_dates:
        coverage_decision = "undetermined"
        route = "human_review"
        fraud_risk = "unknown"
        arb_decision = "needs_human_review"
        error_state = ErrorCode.NEEDS_HUMAN_REVIEW
        rationale = "Pieces justificatives de reparation manquantes ou dossier ambigu (Clause C-03)."
        cited_ids = [ev.evidence_id for ev in form_items[:1]] + clause_ev_ids
    else:
        coverage_decision = "covered"
        route = "automatic"
        fraud_risk = "low"
        arb_decision = "approve"
        est_amount = float(pdf_items[0].attributes["amount_eur"])
        eligible_payout_eur = max(0.0, est_amount - deductible)
        rationale = (
            f"Sinistre collision couvert et coherent. Indemnisation nette : "
            f"{eligible_payout_eur:.0f} EUR (devis {est_amount:.0f} EUR - franchise {deductible:.0f} EUR)."
        )
        cited_ids = (
            [ev.evidence_id for ev in form_items[:1]]
            + [ev.evidence_id for ev in pdf_items]
            + clause_ev_ids
        )

    decision = ArbitrationDecision(
        claim_id=store.claim_id,
        decision=arb_decision,
        rationale=rationale,
        citations=[
            DecisionCitation(
                statement=rationale,
                evidence_ids=cited_ids,
            )
        ],
        error_state=error_state,
    )
    validate_decision_citations(decision, store)

    letter = _build_letter(
        claim_id=store.claim_id,
        coverage_decision=coverage_decision,
        route=route,
        eligible_payout_eur=eligible_payout_eur,
        clauses=clause_ids,
        rationale=rationale,
    )
    return RefereeResult(
        claim_id=store.claim_id,
        coverage_decision=coverage_decision,
        route=route,
        fraud_risk=fraud_risk,
        required_citations=clause_ids,
        eligible_payout_eur=eligible_payout_eur,
        decision=decision,
        letter=letter,
    )


def to_standard_decision_dict(result: RefereeResult, store: EvidenceStore) -> dict[str, object]:
    """Serialize RefereeResult + EvidenceStore to the RESULTS_EXPECTATIONS.md JSON format."""
    evidence_citations: list[str] = []
    for citation in result.decision.citations:
        for ev_id in citation.evidence_ids:
            if ev_id not in evidence_citations:
                evidence_citations.append(ev_id)

    avg_confidence = (
        round(sum(ev.confidence for ev in store.evidences) / len(store.evidences), 2)
        if store.evidences
        else 0.0
    )

    return {
        "claim_id": result.claim_id,
        "decision": result.coverage_decision,
        "route": result.route,
        "fraud_score": store.fraud.score,
        "fraud_signals": list(store.fraud.signals),
        "eligible_amount_eur": result.eligible_payout_eur,
        "citations": evidence_citations + [c for c in result.required_citations if c not in evidence_citations],
        "confidence": avg_confidence,
        "needs_human_review": result.route != "automatic",
        "explanation": result.decision.rationale,
    }

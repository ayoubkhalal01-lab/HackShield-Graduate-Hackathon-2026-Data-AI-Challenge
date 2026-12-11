"""Blind referee reading ONLY a validated EvidenceStore (never raw claim files).

Payout rule (Clause C-05):
- When a covered claim is accepted for automatic processing, the eligible payout is:
  max(0.0, estimate_amount_eur - deductible_eur).
"""

from dataclasses import dataclass
import math
import re
import time
from typing import Literal, Optional

from vericlaim.audit import (
    AuditTrail,
    get_audit_trail,
    get_latest_audit_trail_for_claim,
    register_audit_trail,
    safe_record_audit_event,
)
from vericlaim.schemas import (
    ArbitrationDecision,
    DecisionCitation,
    ErrorCode,
    EvidenceItem,
    EvidenceStore,
)
from vericlaim.validation import VeriClaimValidationError, validate_decision_citations

# Minimum confidence required on critical evidence (form, repair estimate, policy status)
# to allow an automatic decision. Operational agents emit >= 0.90 for reliable extractions
# (form: 1.0, native/hybrid/OCR PDF: 0.90-0.99, valid policy: 0.98); values below 0.70
# indicate unreliable extraction and must be routed to human_review.
MIN_CRITICAL_EVIDENCE_CONFIDENCE: float = 0.70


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
    decision_rule_id: Optional[str] = None
    trace_id: Optional[str] = None


def _find_by_source(store: EvidenceStore, source_type: str) -> list[EvidenceItem]:
    return [ev for ev in store.evidences if ev.source_type == source_type]


def _parse_non_negative_finite_float(value: object) -> float | None:
    """Return a finite non-negative float, or None when missing or invalid."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = float(stripped)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(parsed) or parsed < 0.0:
        return None
    return parsed


def _build_citations_from_ids(statement: str, candidate_ids: list[str]) -> list[DecisionCitation]:
    """Build a DecisionCitation only when real evidence IDs are available (never invent IDs)."""
    deduped = list(dict.fromkeys(ev_id for ev_id in candidate_ids if ev_id))
    if not deduped:
        return []
    return [DecisionCitation(statement=statement, evidence_ids=deduped)]


def _compute_decision_confidence(store: EvidenceStore) -> float:
    """Compute overall confidence without letting high-confidence contract clauses mask weak operational evidence."""
    if not store.evidences:
        return 0.0
    avg_all = sum(ev.confidence for ev in store.evidences) / len(store.evidences)
    operational = [ev for ev in store.evidences if ev.source_type in {"form", "pdf", "image"}]
    if not operational:
        return round(avg_all, 2)
    min_operational = min(ev.confidence for ev in operational)
    return round(min(avg_all, min_operational), 2)


_EVIDENCE_ID_RE = re.compile(r"\bev-[a-z0-9-]+\b")


def _extract_referenced_evidence_ids(texts: list[str], known_ids: set[str]) -> list[str]:
    """Extract only real Evidence IDs present in the store from signal/issue texts."""
    found: list[str] = []
    for text in texts:
        for match in _EVIDENCE_ID_RE.findall(text):
            if match in known_ids and match not in found:
                found.append(match)
    return found


def _categorize_fraud_signals(signals: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Separate observed facts, suspicion signals, and unstructured signals."""
    observed: list[str] = []
    suspicions: list[str] = []
    other: list[str] = []
    for sig in signals:
        stripped = sig.strip()
        if not stripped or stripped == "RAS" or "[FRD_NONE]" in stripped or "[+0.00]" in stripped:
            continue
        if "[Fait observé]" in stripped:
            observed.append(stripped)
        elif "[Signal de suspicion]" in stripped:
            suspicions.append(stripped)
        else:
            other.append(stripped)
    return observed, suspicions, other


def _build_fraud_review_rationale(store: EvidenceStore) -> str:
    """Build a contextual fraud_review rationale from real fraud signals and consistency issues."""
    observed, suspicions, other = _categorize_fraud_signals(store.fraud.signals)
    parts: list[str] = []
    if observed:
        parts.append(f"Faits observes : {'; '.join(observed)}")
    if suspicions:
        parts.append(f"Signaux de suspicion : {'; '.join(suspicions)}")
    if other:
        parts.append(f"Alertes : {'; '.join(other)}")
    if not parts and store.consistency.issues:
        parts.append(f"Incoherences relevees : {'; '.join(store.consistency.issues)}")
    if not parts:
        parts.append(f"Score de fraude eleve ({store.fraud.score:.2f}) ou statut '{store.consistency.status}'")
    return f"Revue fraude requise (score {store.fraud.score:.2f}). {' | '.join(parts)}."


def _build_human_review_rationale(
    store: EvidenceStore,
    *,
    not_in_dates: bool,
    missing_form: bool,
    missing_pdf: bool,
) -> str:
    """Build a contextual human_review rationale distinguishing quality, contradictions, and suspicion."""
    if not_in_dates:
        return "Sinistre hors periode de validite de la police : revue humaine requise (Clauses C-01, C-03)."
    if missing_form:
        return "Donnees de declaration absentes de l'EvidenceStore : revue humaine requise."

    observed, suspicions, other = _categorize_fraud_signals(store.fraud.signals)
    quality_issues = [
        issue
        for issue in store.consistency.issues
        if "Qualite visuelle insuffisante" in issue or "image floue" in issue
    ]
    contradiction_issues = [
        issue
        for issue in store.consistency.issues
        if "Contradiction" in issue or "Incoherence" in issue or "Ecart" in issue
    ]
    remaining_issues = [
        issue
        for issue in store.consistency.issues
        if issue not in quality_issues and issue not in contradiction_issues
    ]

    details: list[str] = []
    if missing_pdf:
        details.append("Devis de reparation manquant (Clause C-03)")
    if quality_issues:
        details.append(f"Probleme de qualite documentaire : {'; '.join(quality_issues)}")
    if contradiction_issues:
        details.append(f"Contradiction a verifier : {'; '.join(contradiction_issues)}")
    if observed:
        details.append(f"Fait observe non conclusif : {'; '.join(observed)}")
    if suspicions:
        details.append(f"Signal de suspicion (non confirme comme fraude) : {'; '.join(suspicions)}")
    if other:
        details.append(f"Element a verifier : {'; '.join(other)}")
    if remaining_issues:
        details.append("; ".join(remaining_issues))

    if not details:
        return "Pieces justificatives de reparation manquantes ou dossier ambigu : revue humaine requise (Clause C-03)."
    return f"Revue humaine requise : {' | '.join(details)}."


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


def arbitrate_blind(
    store: EvidenceStore,
    *,
    audit_trail: Optional[AuditTrail] = None,
    trace_id: Optional[str] = None,
) -> RefereeResult:
    """Arbitrate a claim strictly from its validated EvidenceStore without raw file access."""
    t_arb = time.perf_counter()
    trail: Optional[AuditTrail] = None
    try:
        if audit_trail is not None:
            trail = audit_trail
        elif trace_id is not None:
            trail = get_audit_trail(trace_id) or AuditTrail(
                claim_id=store.claim_id,
                trace_id=trace_id,
            )
        else:
            existing = get_latest_audit_trail_for_claim(store.claim_id)
            if existing is not None and not any(
                ev.stage == "pipeline_completion" for ev in existing.get_events()
            ):
                trail = existing
            else:
                trail = AuditTrail(claim_id=store.claim_id)
        register_audit_trail(trail)
    except Exception:
        trail = None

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
    has_applicable_coverage = bool(
        policy_item
        and policy_item.attributes.get(
            "has_applicable_coverage",
            policy_item.attributes.get("has_collision_coverage"),
        )
    )
    coverage_determinable = bool(
        policy_item.attributes.get("coverage_determinable", True)
        if policy_item
        else True
    )
    applicable_coverage = (
        policy_item.attributes.get("applicable_coverage") if policy_item else None
    )
    in_dates = bool(policy_item and policy_item.attributes.get("within_effective_dates", True))
    policy_is_ambiguous = bool(policy_item and policy_item.attributes.get("policy_is_ambiguous"))

    raw_deductible = policy_item.attributes.get("deductible_eur", 0.0) if policy_item else 0.0
    deductible = _parse_non_negative_finite_float(raw_deductible)
    deductible_invalid = policy_item is not None and deductible is None

    raw_limit = policy_item.attributes.get("coverage_limit_eur") if policy_item else None
    if policy_item is not None and raw_limit is not None:
        coverage_limit = _parse_non_negative_finite_float(raw_limit)
        limit_invalid = coverage_limit is None
    else:
        coverage_limit = None
        limit_invalid = False

    parsed_estimates: list[tuple[EvidenceItem, float]] = []
    estimate_invalid = False
    for pdf_ev in pdf_items:
        parsed_val = _parse_non_negative_finite_float(pdf_ev.attributes.get("amount_eur"))
        if parsed_val is None:
            estimate_invalid = True
            break
        parsed_estimates.append((pdf_ev, parsed_val))

    known_ids = {ev.evidence_id for ev in store.evidences}
    signal_and_issue_ids = _extract_referenced_evidence_ids(
        list(store.fraud.signals) + list(store.consistency.issues),
        known_ids,
    )

    critical_items = form_items + pdf_items + ([policy_item] if policy_item is not None else [])
    low_confidence_items = [
        ev
        for ev in critical_items
        if not math.isfinite(ev.confidence) or ev.confidence < MIN_CRITICAL_EVIDENCE_CONFIDENCE
    ]
    pre_exclusion_low_confidence = [
        ev
        for ev in (form_items + ([policy_item] if policy_item is not None else []))
        if not math.isfinite(ev.confidence) or ev.confidence < MIN_CRITICAL_EVIDENCE_CONFIDENCE
    ]
    has_exclusion = policy_item is not None and (
        incident_type == "mechanical_failure" or not has_applicable_coverage
    )

    clause_items = [item for item in contract_items if "clause_id" in item.attributes]
    clause_ids = tuple(str(item.attributes["clause_id"]) for item in clause_items)
    clause_ev_ids = [item.evidence_id for item in clause_items]
    exclusion_clause_ids = [ev.evidence_id for ev in clause_items if ev.attributes.get("clause_id") == "C-02"] or clause_ev_ids
    fraud_clause_ids = [ev.evidence_id for ev in clause_items if ev.attributes.get("clause_id") in {"C-01", "C-04"}] or clause_ev_ids
    review_clause_ids = [ev.evidence_id for ev in clause_items if ev.attributes.get("clause_id") in {"C-01", "C-03"}] or clause_ev_ids

    eligible_payout_eur: float | None = None
    error_state: ErrorCode | None = None
    citations: list[DecisionCitation] | None = None

    # Decision priority order (STEP 6.3):
    # 1. Missing/ambiguous/invalid policy parameters -> human_review
    # 2. Missing or low-confidence critical declaration/policy evidence -> human_review
    # 3. Significant fraud (inconsistent or score >= 0.50) -> fraud_review (even if an exclusion exists)
    # 4. Ambiguous/contradictory dossier or out-of-dates policy -> human_review (never confirmed fraud)
    # 5. Pure contractual exclusion (C-02) -> not_covered / automatic (never presented as fraud)
    # 6. Missing/invalid/low-confidence repair estimate -> human_review
    # 7. Validated coverage & payout calculation (C-01, C-05) -> covered / automatic
    if policy_item is None:
        decision_rule_id = "DEC_HUMAN_REVIEW_NO_POLICY"
        coverage_decision: Literal["covered", "not_covered", "undetermined"] = "undetermined"
        route: Literal["automatic", "human_review", "fraud_review"] = "human_review"
        fraud_risk: Literal["low", "unknown", "high"] = "unknown"
        arb_decision: Literal["approve", "reject", "needs_human_review"] = "needs_human_review"
        error_state = ErrorCode.NEEDS_HUMAN_REVIEW
        rationale = "Informations de police absentes de l'EvidenceStore : revue humaine requise."
        cited_ids = [ev.evidence_id for ev in form_items[:1]] + clause_ev_ids
    elif policy_is_ambiguous or not coverage_determinable:
        decision_rule_id = "DEC_HUMAN_REVIEW_POLICY_AMBIGUOUS"
        coverage_decision = "undetermined"
        route = "human_review"
        fraud_risk = "unknown"
        arb_decision = "needs_human_review"
        error_state = ErrorCode.NEEDS_HUMAN_REVIEW
        audit_issues = policy_item.attributes.get("policy_audit_issues") or []
        if not coverage_determinable:
            detail = f"garantie non determinable pour le type '{incident_type}'"
        else:
            detail = "; ".join(str(x) for x in audit_issues) if audit_issues else "police incoherente"
        rationale = f"Police ambigue ou garantie indeterminee ({detail}) : revue humaine requise."
        cited_ids = [ev.evidence_id for ev in form_items[:1]] + [policy_item.evidence_id] + review_clause_ids
    elif deductible_invalid or limit_invalid:
        decision_rule_id = "DEC_HUMAN_REVIEW_INVALID_POLICY_AMOUNTS"
        coverage_decision = "undetermined"
        route = "human_review"
        fraud_risk = "unknown"
        arb_decision = "needs_human_review"
        error_state = ErrorCode.NEEDS_HUMAN_REVIEW
        rationale = "Parametres financiers de police invalides (franchise ou plafond) : revue humaine requise."
        cited_ids = [ev.evidence_id for ev in form_items[:1]] + [policy_item.evidence_id] + review_clause_ids
    elif not form_items:
        decision_rule_id = "DEC_HUMAN_REVIEW_MISSING_FORM"
        coverage_decision = "undetermined"
        route = "human_review"
        fraud_risk = "unknown"
        arb_decision = "needs_human_review"
        error_state = ErrorCode.NEEDS_HUMAN_REVIEW
        rationale = "Donnees de declaration absentes de l'EvidenceStore : revue humaine requise."
        cited_ids = [ev.evidence_id for ev in pdf_items] + [policy_item.evidence_id] + review_clause_ids
    elif pre_exclusion_low_confidence:
        decision_rule_id = "DEC_HUMAN_REVIEW_LOW_CONFIDENCE"
        coverage_decision = "undetermined"
        route = "human_review"
        fraud_risk = "unknown"
        arb_decision = "needs_human_review"
        error_state = ErrorCode.NEEDS_HUMAN_REVIEW
        low_refs = ", ".join(
            f"{ev.evidence_id} ({ev.confidence:.2f})" for ev in pre_exclusion_low_confidence
        )
        rationale = (
            f"Confiance insuffisante sur des preuves critiques (< {MIN_CRITICAL_EVIDENCE_CONFIDENCE:.2f} : "
            f"{low_refs}) : revue humaine requise."
        )
        cited_ids = (
            [ev.evidence_id for ev in pre_exclusion_low_confidence]
            + [policy_item.evidence_id]
            + review_clause_ids
        )
    elif store.consistency.status == "inconsistent" or store.fraud.score >= 0.50:
        decision_rule_id = "DEC_FRAUD_REVIEW"
        coverage_decision = "undetermined"
        route = "fraud_review"
        fraud_risk = "high"
        arb_decision = "needs_human_review"
        error_state = ErrorCode.NEEDS_HUMAN_REVIEW
        rationale = _build_fraud_review_rationale(store)
        if has_exclusion:
            rationale = (
                f"{rationale} Note : exclusion contractuelle egalement relevee (Clause C-02), "
                "priorite donnee a la revue fraude."
            )
        fraud_evidence_ids = signal_and_issue_ids or ([ev.evidence_id for ev in form_items] + [ev.evidence_id for ev in pdf_items])
        cited_ids = fraud_evidence_ids + [policy_item.evidence_id] + fraud_clause_ids
        citations = _build_citations_from_ids(
            rationale,
            fraud_evidence_ids,
        ) + _build_citations_from_ids(
            "Revue fraude requise au titre des clauses contractuelles.",
            [policy_item.evidence_id] + fraud_clause_ids,
        )
    elif store.consistency.status == "ambiguous" or not in_dates:
        decision_rule_id = "DEC_HUMAN_REVIEW"
        coverage_decision = "undetermined"
        route = "human_review"
        fraud_risk = "unknown"
        arb_decision = "needs_human_review"
        error_state = ErrorCode.NEEDS_HUMAN_REVIEW
        rationale = _build_human_review_rationale(
            store,
            not_in_dates=not in_dates,
            missing_form=False,
            missing_pdf=not pdf_items,
        )
        cited_ids = (
            signal_and_issue_ids
            + [ev.evidence_id for ev in form_items[:1]]
            + [ev.evidence_id for ev in pdf_items]
            + [policy_item.evidence_id]
            + review_clause_ids
        )
    elif has_exclusion:
        decision_rule_id = "DEC_EXCLUSION_C02"
        coverage_decision = "not_covered"
        route = "automatic"
        fraud_risk = "low"
        arb_decision = "reject"
        if incident_type == "mechanical_failure":
            rationale = "Panne mecanique exclue de la garantie (Clause C-02)."
        else:
            cov_label = applicable_coverage or incident_type
            rationale = f"Garantie '{cov_label}' explicitement absente de la police (Clause C-02)."
        cited_ids = [ev.evidence_id for ev in form_items[:1]] + [policy_item.evidence_id] + exclusion_clause_ids
    elif not pdf_items:
        decision_rule_id = "DEC_HUMAN_REVIEW"
        coverage_decision = "undetermined"
        route = "human_review"
        fraud_risk = "unknown"
        arb_decision = "needs_human_review"
        error_state = ErrorCode.NEEDS_HUMAN_REVIEW
        rationale = _build_human_review_rationale(
            store,
            not_in_dates=False,
            missing_form=False,
            missing_pdf=True,
        )
        cited_ids = (
            signal_and_issue_ids
            + [ev.evidence_id for ev in form_items[:1]]
            + [policy_item.evidence_id]
            + review_clause_ids
        )
    elif estimate_invalid or not parsed_estimates:
        decision_rule_id = "DEC_HUMAN_REVIEW"
        coverage_decision = "undetermined"
        route = "human_review"
        fraud_risk = "unknown"
        arb_decision = "needs_human_review"
        error_state = ErrorCode.NEEDS_HUMAN_REVIEW
        rationale = "Montant du devis absent ou invalide dans les preuves : revue humaine requise."
        cited_ids = (
            [ev.evidence_id for ev in form_items[:1]]
            + [ev.evidence_id for ev in pdf_items]
            + [policy_item.evidence_id]
            + review_clause_ids
        )
    elif low_confidence_items:
        decision_rule_id = "DEC_HUMAN_REVIEW_LOW_CONFIDENCE"
        coverage_decision = "undetermined"
        route = "human_review"
        fraud_risk = "unknown"
        arb_decision = "needs_human_review"
        error_state = ErrorCode.NEEDS_HUMAN_REVIEW
        low_refs = ", ".join(f"{ev.evidence_id} ({ev.confidence:.2f})" for ev in low_confidence_items)
        rationale = (
            f"Confiance insuffisante sur des preuves critiques (< {MIN_CRITICAL_EVIDENCE_CONFIDENCE:.2f} : "
            f"{low_refs}) : revue humaine requise."
        )
        cited_ids = (
            [ev.evidence_id for ev in low_confidence_items]
            + [policy_item.evidence_id]
            + review_clause_ids
        )
    else:
        decision_rule_id = "DEC_COVERED"
        coverage_decision = "covered"
        route = "automatic"
        fraud_risk = "low"
        arb_decision = "approve"
        assert deductible is not None  # guaranteed by deductible_invalid check
        selected_pdf, est_amount = min(parsed_estimates, key=lambda pair: pair[1])
        raw_payout = max(0.0, est_amount - deductible)
        eligible_payout_eur = min(raw_payout, coverage_limit) if coverage_limit is not None else raw_payout
        cov_label = applicable_coverage or incident_type

        multi_note = ""
        if len(parsed_estimates) > 1:
            all_refs = ", ".join(f"{ev.evidence_id} ({amt:.0f} EUR)" for ev, amt in parsed_estimates)
            multi_note = (
                f" Regle multi-devis appliquee : montant le plus conservateur retenu "
                f"({selected_pdf.evidence_id} : {est_amount:.0f} EUR parmi {all_refs})."
            )

        if coverage_limit is not None and raw_payout > coverage_limit:
            rationale = (
                f"Sinistre {cov_label} couvert et coherent. Indemnisation plafonnee : "
                f"{eligible_payout_eur:.0f} EUR (devis {est_amount:.0f} EUR - franchise {deductible:.0f} EUR, "
                f"plafond {coverage_limit:.0f} EUR).{multi_note}"
            )
        else:
            rationale = (
                f"Sinistre {cov_label} couvert et coherent. Indemnisation nette : "
                f"{eligible_payout_eur:.0f} EUR (devis {est_amount:.0f} EUR - franchise {deductible:.0f} EUR)."
                f"{multi_note}"
            )
        cited_ids = (
            [ev.evidence_id for ev in form_items[:1]]
            + [ev.evidence_id for ev in pdf_items]
            + [policy_item.evidence_id]
            + clause_ev_ids
        )
        eligibility_clause_ids = [ev.evidence_id for ev in clause_items if ev.attributes.get("clause_id") == "C-01"] or clause_ev_ids
        payout_clause_ids = [ev.evidence_id for ev in clause_items if ev.attributes.get("clause_id") == "C-05"] or clause_ev_ids
        citations = [
            DecisionCitation(
                statement=f"Garantie {cov_label} active et conditions de couverture verifiees.",
                evidence_ids=[ev.evidence_id for ev in form_items[:1]] + [policy_item.evidence_id] + eligibility_clause_ids,
            ),
            DecisionCitation(
                statement=f"Calcul d'indemnisation applique ({eligible_payout_eur:.0f} EUR).",
                evidence_ids=[ev.evidence_id for ev in pdf_items] + [policy_item.evidence_id] + payout_clause_ids,
            ),
        ]

    if citations is None:
        citations = _build_citations_from_ids(rationale, cited_ids)

    decision = ArbitrationDecision(
        claim_id=store.claim_id,
        decision=arb_decision,
        rationale=rationale,
        citations=citations,
        error_state=error_state,
    )

    cited_unique = list(
        dict.fromkeys(ev_id for c in decision.citations for ev_id in c.evidence_ids)
    )
    arb_status = (
        "fraud_review"
        if route == "fraud_review"
        else ("human_review" if route == "human_review" else "completed")
    )
    safe_record_audit_event(
        trail,
        stage="arbitration",
        status=arb_status,
        rule_id=decision_rule_id,
        evidence_ids=cited_unique,
        details={
            "decision": coverage_decision,
            "route": route,
            "needs_human_review": route != "automatic",
            "eligible_payout_eur": eligible_payout_eur,
        },
        duration_ms=(time.perf_counter() - t_arb) * 1000.0,
    )

    t_cit = time.perf_counter()
    try:
        validate_decision_citations(decision, store)
    except VeriClaimValidationError as exc:
        safe_record_audit_event(
            trail,
            stage="citation_validation",
            status="failed",
            rule_id=decision_rule_id,
            evidence_ids=cited_unique,
            details={"valid": False, "error_code": exc.error.code.value},
            duration_ms=(time.perf_counter() - t_cit) * 1000.0,
        )
        raise

    safe_record_audit_event(
        trail,
        stage="citation_validation",
        status="completed",
        rule_id=decision_rule_id,
        evidence_ids=cited_unique,
        details={"valid": True, "citation_count": len(decision.citations)},
        duration_ms=(time.perf_counter() - t_cit) * 1000.0,
    )

    letter = _build_letter(
        claim_id=store.claim_id,
        coverage_decision=coverage_decision,
        route=route,
        eligible_payout_eur=eligible_payout_eur,
        clauses=clause_ids,
        rationale=rationale,
    )
    safe_record_audit_event(
        trail,
        stage="pipeline_completion",
        status=arb_status,
        rule_id=decision_rule_id,
        evidence_ids=cited_unique,
        details={
            "decision": coverage_decision,
            "route": route,
            "needs_human_review": route != "automatic",
        },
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
        decision_rule_id=decision_rule_id,
        trace_id=trail.trace_id if trail is not None else None,
    )


def to_standard_decision_dict(result: RefereeResult, store: EvidenceStore) -> dict[str, object]:
    """Serialize RefereeResult + EvidenceStore to the RESULTS_EXPECTATIONS.md JSON format."""
    evidence_citations: list[str] = []
    for citation in result.decision.citations:
        for ev_id in citation.evidence_ids:
            if ev_id not in evidence_citations:
                evidence_citations.append(ev_id)

    confidence = _compute_decision_confidence(store)

    return {
        "claim_id": result.claim_id,
        "decision": result.coverage_decision,
        "route": result.route,
        "fraud_score": store.fraud.score,
        "fraud_signals": list(store.fraud.signals),
        "eligible_amount_eur": result.eligible_payout_eur,
        "citations": evidence_citations + [c for c in result.required_citations if c not in evidence_citations],
        "confidence": confidence,
        "needs_human_review": result.route != "automatic",
        "explanation": result.decision.rationale,
    }

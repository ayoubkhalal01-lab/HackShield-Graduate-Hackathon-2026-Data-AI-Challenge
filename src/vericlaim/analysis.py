"""Explainable fraud aggregator and cross-modal consistency auditor.

Fraud scoring rules (bounded in [0.0, 1.0]):
- Baseline score: 0.05
- +0.40: Repair estimate date is strictly earlier than the declared incident date.
- +0.35: Relative discrepancy between declared amount and repair estimate exceeds 30%.
- +0.15: Collision claim has image attachments, none of which show damage markers.
- Missing repair estimate on a collision claim does NOT increase fraud score;
  per Clause C-03 it marks consistency as 'ambiguous' for human review.
"""

from vericlaim.intake import NormalizedClaimDossier
from vericlaim.schemas import ConsistencyCheck, EvidenceItem, FraudAssessment


def assess_fraud_and_consistency(
    dossier: NormalizedClaimDossier,
    evidences: list[EvidenceItem],
) -> tuple[FraudAssessment, ConsistencyCheck]:
    """Compute explainable fraud score/signals and cross-modal consistency status."""
    score = 0.05
    signals: list[str] = []
    issues: list[str] = []

    estimate_items = [ev for ev in evidences if ev.source_type == "pdf"]
    image_items = [ev for ev in evidences if ev.source_type == "image"]

    if dossier.incident_type == "mechanical_failure":
        signals.append("Sinistre declare comme panne mecanique (pas de contradiction de devis).")
        return (
            FraudAssessment(score=round(score, 2), signals=signals),
            ConsistencyCheck(status="consistent", issues=[]),
        )

    if image_items and all(ev.attributes.get("severity") == "none" for ev in image_items):
        image_issue = "Aucune trace de dommage visible sur les images fournies pour une collision."
    else:
        image_issue = None

    if not estimate_items:
        issues.append("Devis de reparation manquant pour un sinistre collision (Clause C-03).")
        if image_issue:
            issues.append(image_issue)
        signals.append("Piece manquante (devis absent) : ne constitue pas un signal de fraude.")
        return (
            FraudAssessment(score=round(score, 2), signals=signals),
            ConsistencyCheck(status="ambiguous", issues=issues),
        )

    est_attrs = estimate_items[0].attributes
    est_amount = float(est_attrs["amount_eur"])
    est_date = str(est_attrs["estimate_date"])

    if est_date < dossier.incident_date:
        score += 0.40
        msg = (
            f"Incoherence temporelle : date du devis ({est_date}) "
            f"anterieure a la date du sinistre ({dossier.incident_date})."
        )
        signals.append(msg)
        issues.append(msg)

    max_amount = max(dossier.estimated_amount_eur, est_amount, 1.0)
    rel_diff = abs(dossier.estimated_amount_eur - est_amount) / max_amount
    if rel_diff > 0.30:
        score += 0.35
        msg = (
            f"Ecart de montant majeur : montant declare ({dossier.estimated_amount_eur:.0f} EUR) "
            f"vs devis ({est_amount:.0f} EUR)."
        )
        signals.append(msg)
        issues.append(msg)

    if image_issue:
        score += 0.15
        signals.append(image_issue)
        issues.append(image_issue)

    score = min(1.0, round(score, 2))
    if not signals:
        signals.append("Aucune incoherence temporelle ou financiere detectee.")

    if score >= 0.50:
        status = "inconsistent"
    elif issues:
        status = "ambiguous"
    else:
        status = "consistent"

    return (
        FraudAssessment(score=score, signals=signals),
        ConsistencyCheck(status=status, issues=issues),
    )

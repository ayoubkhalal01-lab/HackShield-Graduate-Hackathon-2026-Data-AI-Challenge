"""Form specialist agent extracting structured facts from claim declarations."""

from vericlaim.intake import NormalizedClaimDossier
from vericlaim.schemas import EvidenceItem


def analyze_form(dossier: NormalizedClaimDossier) -> list[EvidenceItem]:
    """Extract declared incident date, type, and estimated amount as EvidenceItems."""
    return [
        EvidenceItem(
            evidence_id="ev-form-incident-date",
            source_type="form",
            source_ref=f"{dossier.claim_id}#/incident/date",
            claim=f"La date du sinistre declaree est le {dossier.incident_date}.",
            confidence=1.0,
            attributes={
                "incident_date": dossier.incident_date,
                "incident_type": dossier.incident_type,
                "description": dossier.incident_description,
            },
        ),
        EvidenceItem(
            evidence_id="ev-form-estimated-amount",
            source_type="form",
            source_ref=f"{dossier.claim_id}#/estimated_amount_eur",
            claim=f"Le montant estime declare est de {dossier.estimated_amount_eur:.0f} EUR.",
            confidence=1.0,
            attributes={"estimated_amount_eur": dossier.estimated_amount_eur},
        ),
    ]

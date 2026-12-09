"""Deterministic orchestrator coordinating specialist agents into a validated EvidenceStore."""

from pathlib import Path

from vericlaim.agents import (
    analyze_contract,
    analyze_document,
    analyze_form,
    analyze_image,
)
from vericlaim.analysis import assess_fraud_and_consistency
from vericlaim.config import EVIDENCE_STORE_SCHEMA_PATH, SYNTHETIC_DATASET_DIR
from vericlaim.intake import NormalizedClaimDossier
from vericlaim.schemas import EvidenceItem, EvidenceStore
from vericlaim.validation import validate_evidence_store

_DEFAULT_CONTRACT_PATH = SYNTHETIC_DATASET_DIR / "contracts" / "auto-policy-synthetic.md"


def run_evidence_pipeline(
    dossier: NormalizedClaimDossier,
    contract_path: Path = _DEFAULT_CONTRACT_PATH,
    schema_path: Path = EVIDENCE_STORE_SCHEMA_PATH,
) -> EvidenceStore:
    """Execute specialist agents deterministically and return a schema-validated EvidenceStore."""
    evidences: list[EvidenceItem] = []
    evidences.extend(analyze_form(dossier))

    has_repair_estimate = False
    for attachment in dossier.attachments:
        if attachment.modality == "image":
            evidences.extend(analyze_image(attachment.path))
        elif attachment.modality == "pdf":
            has_repair_estimate = True
            evidences.extend(analyze_document(attachment.path))

    fraud, consistency = assess_fraud_and_consistency(dossier, evidences)
    evidences.extend(
        analyze_contract(
            dossier=dossier,
            has_repair_estimate=has_repair_estimate,
            consistency_status=consistency.status,
            contract_path=contract_path,
        )
    )

    payload = {
        "claim_id": dossier.claim_id,
        "domain": dossier.domain,
        "evidences": [item.model_dump() for item in evidences],
        "fraud": fraud.model_dump(),
        "consistency": consistency.model_dump(),
    }
    return validate_evidence_store(payload, schema_path=schema_path)

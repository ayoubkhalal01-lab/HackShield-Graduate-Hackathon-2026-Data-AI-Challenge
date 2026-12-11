"""Deterministic orchestrator coordinating specialist agents into a validated EvidenceStore."""

from pathlib import Path
import time
from typing import Optional

from vericlaim.agents import (
    analyze_contract,
    analyze_document,
    analyze_form,
    analyze_image,
)
from vericlaim.analysis import assess_fraud_and_consistency
from vericlaim.audit import AuditTrail, register_audit_trail, safe_record_audit_event
from vericlaim.config import EVIDENCE_STORE_SCHEMA_PATH, SYNTHETIC_DATASET_DIR
from vericlaim.intake import NormalizedClaimDossier
from vericlaim.schemas import EvidenceItem, EvidenceStore
from vericlaim.validation import VeriClaimValidationError, validate_evidence_store

_DEFAULT_CONTRACT_PATH = SYNTHETIC_DATASET_DIR / "contracts" / "auto-policy-synthetic.md"


def _deduplicate_evidence_ids(evidences: list[EvidenceItem]) -> list[EvidenceItem]:
    """Ensure every EvidenceItem in a store has a unique evidence_id."""
    used_ids: set[str] = set()
    unique: list[EvidenceItem] = []
    for item in evidences:
        candidate = item.evidence_id
        if candidate not in used_ids:
            used_ids.add(candidate)
            unique.append(item)
            continue

        suffix = 2
        while f"{item.evidence_id}-{suffix}" in used_ids:
            suffix += 1
        deduped_id = f"{item.evidence_id}-{suffix}"
        used_ids.add(deduped_id)
        unique.append(item.model_copy(update={"evidence_id": deduped_id}))
    return unique


def run_evidence_pipeline(
    dossier: NormalizedClaimDossier,
    contract_path: Path = _DEFAULT_CONTRACT_PATH,
    schema_path: Path = EVIDENCE_STORE_SCHEMA_PATH,
    audit_trail: Optional[AuditTrail] = None,
    trace_id: Optional[str] = None,
) -> EvidenceStore:
    """Execute specialist agents deterministically and return a schema-validated EvidenceStore."""
    try:
        trail: Optional[AuditTrail] = audit_trail or AuditTrail(
            claim_id=dossier.claim_id,
            trace_id=trace_id,
        )
        register_audit_trail(trail)
    except Exception:
        trail = None

    safe_record_audit_event(
        trail,
        stage="intake",
        status="completed",
        details={
            "domain": dossier.domain,
            "incident_type": dossier.incident_type,
            "attachment_count": len(dossier.attachments),
        },
    )

    evidences: list[EvidenceItem] = []

    t_form = time.perf_counter()
    form_evs = analyze_form(dossier)
    evidences.extend(form_evs)
    safe_record_audit_event(
        trail,
        stage="form_extraction",
        status="completed",
        evidence_ids=[ev.evidence_id for ev in form_evs],
        details={"extracted_count": len(form_evs)},
        duration_ms=(time.perf_counter() - t_form) * 1000.0,
    )

    image_attachments = [att for att in dossier.attachments if att.modality == "image"]
    if image_attachments:
        t_img = time.perf_counter()
        img_evs: list[EvidenceItem] = []
        for attachment in image_attachments:
            try:
                img_evs.extend(analyze_image(attachment.path))
            except VeriClaimValidationError as exc:
                safe_record_audit_event(
                    trail,
                    stage="image_analysis",
                    status="failed",
                    details={
                        "error_code": exc.error.code.value,
                        "source_ref": attachment.declared_ref,
                    },
                    duration_ms=(time.perf_counter() - t_img) * 1000.0,
                )
                raise
        evidences.extend(img_evs)
        safe_record_audit_event(
            trail,
            stage="image_analysis",
            status="completed",
            evidence_ids=[ev.evidence_id for ev in img_evs],
            details={"image_count": len(image_attachments)},
            duration_ms=(time.perf_counter() - t_img) * 1000.0,
        )

    pdf_attachments = [att for att in dossier.attachments if att.modality == "pdf"]
    has_repair_estimate = bool(pdf_attachments)
    if pdf_attachments:
        t_doc = time.perf_counter()
        doc_evs: list[EvidenceItem] = []
        for attachment in pdf_attachments:
            try:
                doc_evs.extend(analyze_document(attachment.path))
            except VeriClaimValidationError as exc:
                safe_record_audit_event(
                    trail,
                    stage="document_extraction",
                    status="failed",
                    details={
                        "error_code": exc.error.code.value,
                        "source_ref": attachment.declared_ref,
                    },
                    duration_ms=(time.perf_counter() - t_doc) * 1000.0,
                )
                raise
        evidences.extend(doc_evs)
        safe_record_audit_event(
            trail,
            stage="document_extraction",
            status="completed",
            evidence_ids=[ev.evidence_id for ev in doc_evs],
            details={"document_count": len(pdf_attachments)},
            duration_ms=(time.perf_counter() - t_doc) * 1000.0,
        )

    t_analysis = time.perf_counter()
    fraud, consistency = assess_fraud_and_consistency(dossier, evidences)
    analysis_ms = (time.perf_counter() - t_analysis) * 1000.0
    safe_record_audit_event(
        trail,
        stage="consistency_analysis",
        status="completed" if consistency.status == "consistent" else "warning",
        details={
            "consistency_status": consistency.status,
            "issue_count": len(consistency.issues),
        },
        duration_ms=analysis_ms,
    )
    safe_record_audit_event(
        trail,
        stage="fraud_analysis",
        status=(
            "fraud_review"
            if fraud.score >= 0.50
            else ("warning" if fraud.score > 0.05 else "completed")
        ),
        details={
            "fraud_score": fraud.score,
            "signal_count": len(fraud.signals),
        },
        duration_ms=analysis_ms,
    )

    t_contract = time.perf_counter()
    try:
        contract_evs = analyze_contract(
            dossier=dossier,
            has_repair_estimate=has_repair_estimate,
            consistency_status=consistency.status,
            contract_path=contract_path,
        )
    except VeriClaimValidationError as exc:
        safe_record_audit_event(
            trail,
            stage="contract_analysis",
            status="failed",
            details={"error_code": exc.error.code.value},
            duration_ms=(time.perf_counter() - t_contract) * 1000.0,
        )
        raise
    evidences.extend(contract_evs)
    safe_record_audit_event(
        trail,
        stage="contract_analysis",
        status="completed",
        evidence_ids=[ev.evidence_id for ev in contract_evs],
        details={"contract_evidence_count": len(contract_evs)},
        duration_ms=(time.perf_counter() - t_contract) * 1000.0,
    )

    t_collect = time.perf_counter()
    evidences = _deduplicate_evidence_ids(evidences)

    payload = {
        "claim_id": dossier.claim_id,
        "domain": dossier.domain,
        "evidences": [item.model_dump() for item in evidences],
        "fraud": fraud.model_dump(),
        "consistency": consistency.model_dump(),
    }
    try:
        store = validate_evidence_store(payload, schema_path=schema_path)
    except VeriClaimValidationError as exc:
        safe_record_audit_event(
            trail,
            stage="evidence_collection",
            status="failed",
            details={"error_code": exc.error.code.value},
            duration_ms=(time.perf_counter() - t_collect) * 1000.0,
        )
        raise

    safe_record_audit_event(
        trail,
        stage="evidence_collection",
        status="completed",
        evidence_ids=[ev.evidence_id for ev in store.evidences],
        details={"evidence_count": len(store.evidences)},
        duration_ms=(time.perf_counter() - t_collect) * 1000.0,
    )
    return store

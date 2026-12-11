"""Official JSON Schema and citation integrity validation for VeriClaim."""

import json
from pathlib import Path
from typing import Any

import jsonschema
from pydantic import ValidationError

from vericlaim.config import EVIDENCE_STORE_SCHEMA_PATH
from vericlaim.schemas import ArbitrationDecision, ErrorCode, ErrorDetail, EvidenceStore


class VeriClaimValidationError(Exception):
    """Base exception carrying a structured VeriClaim error state."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error = ErrorDetail(code=code, message=message, details=details or {})


class ContractValidationError(VeriClaimValidationError):
    """Raised when an EvidenceStore payload violates the official contract."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(ErrorCode.INVALID_INPUT, message, details)


class CitationValidationError(VeriClaimValidationError):
    """Raised when a decision cites an evidence_id absent from the EvidenceStore."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(ErrorCode.CITATION_INVALID, message, details)


def load_official_schema(schema_path: Path = EVIDENCE_STORE_SCHEMA_PATH) -> dict[str, Any]:
    """Load the official EvidenceStore JSON Schema from disk."""
    try:
        with schema_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContractValidationError(
            f"Unable to read or parse schema file {schema_path.name}: {exc}",
            details={"path": str(schema_path), "error": type(exc).__name__},
        ) from exc


def validate_evidence_store(
    payload: dict[str, Any],
    schema_path: Path = EVIDENCE_STORE_SCHEMA_PATH,
) -> EvidenceStore:
    """Validate a raw dictionary against the official JSON Schema and Pydantic model."""
    if not isinstance(payload, dict):
        raise ContractValidationError("EvidenceStore payload must be a JSON object.")

    schema = load_official_schema(schema_path)
    try:
        jsonschema.validate(instance=payload, schema=schema)
    except jsonschema.ValidationError as exc:
        raise ContractValidationError(
            f"JSON Schema validation failed: {exc.message}",
            details={"path": list(exc.path), "validator": exc.validator},
        ) from exc

    try:
        return EvidenceStore.model_validate(payload)
    except ValidationError as exc:
        raise ContractValidationError(
            "Pydantic validation failed for EvidenceStore.",
            details={"errors": exc.errors()},
        ) from exc


def validate_decision_citations(decision: ArbitrationDecision, store: EvidenceStore) -> None:
    """Ensure every cited evidence_id exists in the validated EvidenceStore."""
    if decision.claim_id != store.claim_id:
        raise ContractValidationError(
            f"Decision claim_id '{decision.claim_id}' does not match EvidenceStore '{store.claim_id}'."
        )

    known_ids = {item.evidence_id for item in store.evidences}
    missing_ids: list[str] = []

    for citation in decision.citations:
        for evidence_id in citation.evidence_ids:
            if evidence_id not in known_ids:
                missing_ids.append(evidence_id)

    if missing_ids:
        raise CitationValidationError(
            f"Decision references unknown evidence_id(s): {', '.join(missing_ids)}",
            details={"missing_evidence_ids": missing_ids},
        )

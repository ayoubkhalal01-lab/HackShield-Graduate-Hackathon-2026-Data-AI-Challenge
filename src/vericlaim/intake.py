"""Intake validation, normalization, and attachment classification."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

from vericlaim.schemas import ErrorCode
from vericlaim.validation import VeriClaimValidationError

SUPPORTED_IMAGE_EXTENSIONS = {".svg", ".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_DOCUMENT_EXTENSIONS = {".txt", ".pdf", ".md"}


class IntakeError(VeriClaimValidationError):
    """Raised when an incoming claim dossier fails structural or file validation."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(ErrorCode.INVALID_INPUT, message, details)


@dataclass(frozen=True)
class ClassifiedAttachment:
    """Normalized attachment with resolved path and modality."""

    modality: Literal["image", "pdf"]
    path: Path
    declared_ref: str


@dataclass(frozen=True)
class NormalizedPolicy:
    """Normalized policy context associated with a claim."""

    policy_id: str
    effective_from: str | None
    effective_to: str | None
    coverages: tuple[str, ...]
    deductible_eur: float
    coverage_limit_eur: float | None = None


@dataclass(frozen=True)
class NormalizedClaimDossier:
    """Validated and normalized claim dossier ready for specialist agents."""

    claim_id: str
    domain: Literal["auto"]
    incident_date: str
    incident_type: str
    incident_description: str
    estimated_amount_eur: float
    policy: NormalizedPolicy
    attachments: tuple[ClassifiedAttachment, ...]
    declared_at: str | None = None


def _classify_attachment(raw_entry: str | dict[str, Any], base_dir: Path) -> ClassifiedAttachment:
    if isinstance(raw_entry, str):
        raw_path = raw_entry
        declared_type = None
    elif isinstance(raw_entry, dict) and isinstance(raw_entry.get("path"), str):
        raw_path = raw_entry["path"]
        declared_type = raw_entry.get("type")
    else:
        raise IntakeError("Attachment entry must be a path string or object with 'path'.")

    resolved = (base_dir / raw_path).resolve()
    if not resolved.exists() or not resolved.is_file():
        raise IntakeError(
            f"Missing attachment file: {raw_path}",
            details={"path": str(resolved)},
        )

    suffix = resolved.suffix.lower()
    if suffix in SUPPORTED_IMAGE_EXTENSIONS:
        modality: Literal["image", "pdf"] = "image"
    elif suffix in SUPPORTED_DOCUMENT_EXTENSIONS:
        modality = "pdf"
    else:
        raise IntakeError(
            f"Unsupported attachment file extension '{suffix}' for '{raw_path}'.",
            details={"extension": suffix, "path": raw_path},
        )

    if declared_type is not None and declared_type not in {"image", "pdf"}:
        raise IntakeError(
            f"Unsupported attachment type '{declared_type}' for '{raw_path}'.",
            details={"type": declared_type},
        )

    return ClassifiedAttachment(modality=modality, path=resolved, declared_ref=raw_path)


def _parse_optional_limit(raw_limit: Any) -> float | None:
    if raw_limit is None:
        return None
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, (int, float)) or raw_limit < 0:
        raise IntakeError("Invalid 'coverage_limit_eur' in policy.")
    return float(raw_limit)


def _parse_deductible(raw_deductible: Any) -> float:
    if isinstance(raw_deductible, bool) or not isinstance(raw_deductible, (int, float)):
        raise IntakeError("Invalid 'deductible_eur' in policy.")
    return float(raw_deductible)


def _normalize_coverages(raw_cov: Any) -> tuple[str, ...]:
    if raw_cov is None:
        return ()
    if isinstance(raw_cov, str):
        stripped = raw_cov.strip()
        return (stripped,) if stripped else ()
    if isinstance(raw_cov, list):
        return tuple(str(item).strip() for item in raw_cov if isinstance(item, str) and item.strip())
    raise IntakeError("Policy 'coverage' must be a string or list of strings.")


def normalize_claim_dict(
    raw_claim: dict[str, Any],
    base_dir: Path,
    policy_lookup: dict[str, dict[str, Any]] | None = None,
) -> NormalizedClaimDossier:
    """Validate and normalize a claim dictionary from sample-claim or synthetic-dataset."""
    if not isinstance(raw_claim, dict):
        raise IntakeError("Claim payload must be a JSON object.")

    claim_id = raw_claim.get("claim_id")
    incident = raw_claim.get("incident")
    if not isinstance(claim_id, str) or not claim_id.strip():
        raise IntakeError("Missing or invalid 'claim_id'.")
    if not isinstance(incident, dict):
        raise IntakeError("Missing or invalid 'incident' object.")

    incident_date = incident.get("date")
    incident_desc = incident.get("description")
    if not isinstance(incident_date, str) or not isinstance(incident_desc, str):
        raise IntakeError("Incident must include string 'date' and 'description'.")

    amount = raw_claim.get("estimated_amount_eur", incident.get("estimated_amount_eur"))
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or amount < 0:
        raise IntakeError("Missing or invalid 'estimated_amount_eur'.")

    incident_type = incident.get("type")
    if not isinstance(incident_type, str) or not incident_type.strip():
        desc_lower = incident_desc.lower()
        if "mecani" in desc_lower or "engine" in desc_lower:
            incident_type = "mechanical_failure"
        else:
            incident_type = "collision"

    # Policy resolution: either embedded (sample-claim) or looked up by policy_id (synthetic-dataset)
    if isinstance(raw_claim.get("policy"), dict):
        p = raw_claim["policy"]
        policy = NormalizedPolicy(
            policy_id=str(p.get("policy_id", "POL-UNKNOWN")),
            effective_from=p.get("effective_from"),
            effective_to=p.get("effective_to"),
            coverages=_normalize_coverages(p.get("coverage")),
            deductible_eur=_parse_deductible(p.get("deductible_eur", 0)),
            coverage_limit_eur=_parse_optional_limit(p.get("coverage_limit_eur")),
        )
    elif isinstance(raw_claim.get("policy_id"), str) and policy_lookup:
        pid = raw_claim["policy_id"]
        if pid not in policy_lookup:
            raise IntakeError(f"Unknown policy_id '{pid}'.", details={"policy_id": pid})
        p = policy_lookup[pid]
        policy = NormalizedPolicy(
            policy_id=pid,
            effective_from=p.get("effective_from"),
            effective_to=p.get("effective_to"),
            coverages=_normalize_coverages(p.get("coverage")),
            deductible_eur=_parse_deductible(p.get("deductible_eur", 0)),
            coverage_limit_eur=_parse_optional_limit(p.get("coverage_limit_eur")),
        )
    else:
        raise IntakeError("Claim must include 'policy' object or valid 'policy_id'.")

    raw_attachments = raw_claim.get("attachments")
    if not isinstance(raw_attachments, list) or not raw_attachments:
        raise IntakeError("Claim must include at least one attachment.")

    classified = tuple(_classify_attachment(item, base_dir) for item in raw_attachments)
    domain = raw_claim.get("domain", "auto")
    if domain != "auto":
        raise IntakeError(f"Unsupported domain '{domain}'.")

    return NormalizedClaimDossier(
        claim_id=claim_id,
        domain="auto",
        incident_date=incident_date,
        incident_type=incident_type,
        incident_description=incident_desc,
        estimated_amount_eur=float(amount),
        policy=policy,
        attachments=classified,
        declared_at=raw_claim.get("declared_at"),
    )


def _read_json_file(path: Path) -> Any:
    """Read and parse a UTF-8 JSON file, raising IntakeError on I/O or decode failure."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IntakeError(
            f"Unable to read or parse JSON file {path.name}: {exc}",
            details={"path": str(path), "error": type(exc).__name__},
        ) from exc


def load_sample_claim(claim_dir: Path) -> NormalizedClaimDossier:
    """Load and normalize a standalone claim directory containing claim.json."""
    claim_file = claim_dir / "claim.json"
    if not claim_file.exists():
        raise IntakeError(f"Missing claim.json in {claim_dir}.")
    raw = _read_json_file(claim_file)
    return normalize_claim_dict(raw, claim_dir)


def load_synthetic_dataset(dataset_dir: Path) -> list[NormalizedClaimDossier]:
    """Load and normalize all synthetic dataset claims with their policies."""
    claims_file = dataset_dir / "claims.json"
    policies_file = dataset_dir / "policies.json"
    if not claims_file.exists() or not policies_file.exists():
        raise IntakeError(f"Missing claims.json or policies.json in {dataset_dir}.")

    raw_claims = _read_json_file(claims_file)
    raw_policies = _read_json_file(policies_file)
    if not isinstance(raw_claims, list) or not isinstance(raw_policies, list):
        raise IntakeError("claims.json and policies.json must contain JSON arrays.")

    policy_lookup: dict[str, dict[str, Any]] = {}
    for policy in raw_policies:
        if not isinstance(policy, dict) or not isinstance(policy.get("policy_id"), str):
            raise IntakeError("Each entry in policies.json must be an object with 'policy_id'.")
        policy_lookup[policy["policy_id"]] = policy

    return [normalize_claim_dict(item, dataset_dir, policy_lookup) for item in raw_claims]

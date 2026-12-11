"""Contract reasoner agent loading policy clauses and checking coverage."""

from datetime import datetime
from pathlib import Path
import re
from typing import Any

from vericlaim.config import SYNTHETIC_DATASET_DIR
from vericlaim.intake import NormalizedClaimDossier, NormalizedPolicy
from vericlaim.schemas import ErrorCode, EvidenceItem
from vericlaim.validation import VeriClaimValidationError

_CLAUSE_RE = re.compile(r"^##\s+Clause\s+(C-\d+)\s*-\s*(.+)$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DEFAULT_CONTRACT_PATH = SYNTHETIC_DATASET_DIR / "contracts" / "auto-policy-synthetic.md"

_COVERAGE_ALIASES: dict[str, str] = {
    "collision_damage": "collision_damage",
    "dommages_collision": "collision_damage",
    "theft": "theft",
    "vol": "theft",
    "glass": "glass",
    "bris_de_glace": "glass",
    "glass_breakage": "glass",
    "third_party_liability": "third_party_liability",
    "responsabilite_civile": "third_party_liability",
}

_INCIDENT_TO_COVERAGE: dict[str, str] = {
    "collision": "collision_damage",
    "theft": "theft",
    "vol": "theft",
    "glass": "glass",
    "glass_breakage": "glass",
    "bris_de_glace": "glass",
    "third_party_liability": "third_party_liability",
    "responsabilite_civile": "third_party_liability",
}


class ContractExtractionError(VeriClaimValidationError):
    """Raised when a contract markdown file cannot be read or lacks required clauses."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(ErrorCode.EXTRACTION_FAILED, message, details)


def load_contract_clauses(contract_path: Path = _DEFAULT_CONTRACT_PATH) -> dict[str, dict[str, str]]:
    """Parse markdown contract clauses into a mapping keyed by clause ID (e.g. C-01)."""
    try:
        raw_text = contract_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        raise ContractExtractionError(
            f"Unable to read or decode contract file {contract_path.name}: {exc}",
            details={"path": str(contract_path), "error": type(exc).__name__},
        ) from exc

    clauses: dict[str, dict[str, str]] = {}
    current_id: str | None = None
    current_title: str = ""
    buffer: list[str] = []

    for line in raw_text.splitlines():
        match = _CLAUSE_RE.match(line.strip())
        if match:
            if current_id is not None:
                clauses[current_id] = {"title": current_title, "text": " ".join(buffer).strip()}
            next_id = match.group(1)
            if next_id in clauses:
                raise ContractExtractionError(
                    f"Duplicate contract clause '{next_id}' found in {contract_path.name}.",
                    details={"clause_id": next_id, "path": str(contract_path), "reason": "duplicate_clause"},
                )
            current_id = next_id
            current_title = match.group(2).strip()
            buffer = []
        elif current_id is not None and line.strip():
            buffer.append(line.strip())

    if current_id is not None:
        clauses[current_id] = {"title": current_title, "text": " ".join(buffer).strip()}

    return clauses


def _is_valid_iso_date(value: str | None) -> bool:
    if not value or not _ISO_DATE_RE.fullmatch(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def _audit_policy(policy: NormalizedPolicy, incident_date: str) -> tuple[bool, bool, list[str]]:
    """Audit policy consistency and effective dates without inventing coverage."""
    issues: list[str] = []
    if not policy.coverages:
        issues.append("Aucune garantie definie sur la police.")
    if policy.deductible_eur < 0:
        issues.append(f"Franchise negative invalide ({policy.deductible_eur:.2f} EUR).")

    from_valid = policy.effective_from is None or _is_valid_iso_date(policy.effective_from)
    to_valid = policy.effective_to is None or _is_valid_iso_date(policy.effective_to)
    if not from_valid or not to_valid:
        issues.append("Dates d'effet de la police invalides.")
    elif policy.effective_from and policy.effective_to and policy.effective_from > policy.effective_to:
        issues.append(
            f"Dates d'effet inversees ({policy.effective_from} > {policy.effective_to})."
        )

    if not from_valid or not to_valid or (
        policy.effective_from and policy.effective_to and policy.effective_from > policy.effective_to
    ):
        in_dates = False
    else:
        in_dates = _within_effective_dates(incident_date, policy.effective_from, policy.effective_to)

    return bool(issues), in_dates, issues


def _normalize_policy_coverages(coverages: tuple[str, ...]) -> set[str]:
    result: set[str] = set()
    for cov in coverages:
        key = cov.strip().lower().replace(" ", "_")
        result.add(_COVERAGE_ALIASES.get(key, key))
    return result


def _has_collision_coverage(coverages: tuple[str, ...]) -> bool:
    return "collision_damage" in _normalize_policy_coverages(coverages)


def _within_effective_dates(incident_date: str, effective_from: str | None, effective_to: str | None) -> bool:
    if effective_from and incident_date < effective_from:
        return False
    if effective_to and incident_date > effective_to:
        return False
    return True


def analyze_contract(
    dossier: NormalizedClaimDossier,
    has_repair_estimate: bool,
    consistency_status: str,
    contract_path: Path = _DEFAULT_CONTRACT_PATH,
) -> list[EvidenceItem]:
    """Select applicable policy clauses and emit contract EvidenceItems with clause citations."""
    clauses = load_contract_clauses(contract_path)
    policy = dossier.policy
    normalized_coverages = _normalize_policy_coverages(policy.coverages)
    has_collision = "collision_damage" in normalized_coverages
    policy_is_ambiguous, in_dates, policy_audit_issues = _audit_policy(policy, dossier.incident_date)

    incident_key = dossier.incident_type.strip().lower().replace(" ", "_")
    applicable_coverage = _INCIDENT_TO_COVERAGE.get(incident_key)
    is_mechanical_exclusion = incident_key == "mechanical_failure"
    coverage_determinable = is_mechanical_exclusion or applicable_coverage is not None

    if is_mechanical_exclusion:
        has_applicable_coverage = False
        exclusion_reason: str | None = "mechanical_failure"
    elif applicable_coverage is not None:
        has_applicable_coverage = applicable_coverage in normalized_coverages
        exclusion_reason = None if has_applicable_coverage else "missing_applicable_coverage"
    else:
        has_applicable_coverage = False
        exclusion_reason = None

    if policy_is_ambiguous or not coverage_determinable:
        coverage_status = "ambiguous_policy"
    elif not in_dates:
        coverage_status = "out_of_effective_dates"
    elif is_mechanical_exclusion or not has_applicable_coverage:
        coverage_status = "excluded"
    else:
        coverage_status = "covered"

    policy_attributes: dict[str, Any] = {
        "policy_id": policy.policy_id,
        "coverages": list(policy.coverages),
        "normalized_coverages": sorted(normalized_coverages),
        "applicable_coverage": applicable_coverage,
        "has_collision_coverage": has_collision,
        "has_applicable_coverage": has_applicable_coverage,
        "coverage_determinable": coverage_determinable,
        "exclusion_reason": exclusion_reason,
        "within_effective_dates": in_dates,
        "deductible_eur": policy.deductible_eur,
        "coverage_status": coverage_status,
        "policy_is_ambiguous": policy_is_ambiguous,
        "policy_audit_issues": policy_audit_issues,
    }
    if policy.coverage_limit_eur is not None:
        policy_attributes["coverage_limit_eur"] = policy.coverage_limit_eur

    evidences: list[EvidenceItem] = [
        EvidenceItem(
            evidence_id="ev-contract-policy-status",
            source_type="contract",
            source_ref=f"{policy.policy_id}#coverage",
            claim=(
                f"Police {policy.policy_id} : garanties={list(policy.coverages)}, "
                f"garantie_applicable={applicable_coverage or 'aucune'}, "
                f"franchise={policy.deductible_eur:.0f} EUR, dates_valides={in_dates}, "
                f"statut={coverage_status}."
            ),
            confidence=0.98 if (not policy_is_ambiguous and coverage_determinable) else 0.70,
            attributes=policy_attributes,
        )
    ]

    selected_clauses: list[str] = []
    if policy_is_ambiguous or not in_dates or not coverage_determinable:
        selected_clauses.extend(["C-01", "C-03"])
    elif is_mechanical_exclusion or not has_applicable_coverage:
        selected_clauses.append("C-02")
    else:
        if not has_repair_estimate:
            selected_clauses.append("C-03")
        elif consistency_status == "inconsistent":
            selected_clauses.extend(["C-01", "C-04"])
        else:
            selected_clauses.extend(["C-01", "C-05"])

    for cid in selected_clauses:
        if cid not in clauses:
            raise ContractExtractionError(
                f"Required contract clause '{cid}' not found in {contract_path.name}.",
                details={"clause_id": cid, "path": str(contract_path)},
            )
        clause = clauses[cid]
        evidences.append(
            EvidenceItem(
                evidence_id=f"ev-contract-{cid.lower()}",
                source_type="contract",
                source_ref=f"{contract_path.name}#{cid}",
                claim=f"Clause {cid} ({clause['title']}) : {clause['text']}",
                confidence=0.97,
                attributes={"clause_id": cid, "title": clause["title"]},
            )
        )

    return evidences

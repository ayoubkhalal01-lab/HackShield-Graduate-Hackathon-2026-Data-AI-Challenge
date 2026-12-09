"""Contract reasoner agent loading policy clauses and checking coverage."""

from pathlib import Path
import re

from vericlaim.config import SYNTHETIC_DATASET_DIR
from vericlaim.intake import NormalizedClaimDossier
from vericlaim.schemas import EvidenceItem

_CLAUSE_RE = re.compile(r"^##\s+Clause\s+(C-\d+)\s*-\s*(.+)$")
_DEFAULT_CONTRACT_PATH = SYNTHETIC_DATASET_DIR / "contracts" / "auto-policy-synthetic.md"


def load_contract_clauses(contract_path: Path = _DEFAULT_CONTRACT_PATH) -> dict[str, dict[str, str]]:
    """Parse markdown contract clauses into a mapping keyed by clause ID (e.g. C-01)."""
    clauses: dict[str, dict[str, str]] = {}
    current_id: str | None = None
    current_title: str = ""
    buffer: list[str] = []

    for line in contract_path.read_text(encoding="utf-8").splitlines():
        match = _CLAUSE_RE.match(line.strip())
        if match:
            if current_id is not None:
                clauses[current_id] = {"title": current_title, "text": " ".join(buffer).strip()}
            current_id = match.group(1)
            current_title = match.group(2).strip()
            buffer = []
        elif current_id is not None and line.strip():
            buffer.append(line.strip())

    if current_id is not None:
        clauses[current_id] = {"title": current_title, "text": " ".join(buffer).strip()}

    return clauses


def _has_collision_coverage(coverages: tuple[str, ...]) -> bool:
    normalized = {c.lower().replace(" ", "_") for c in coverages}
    return "collision_damage" in normalized or "dommages_collision" in normalized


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
    has_collision = _has_collision_coverage(policy.coverages)
    in_dates = _within_effective_dates(dossier.incident_date, policy.effective_from, policy.effective_to)

    evidences: list[EvidenceItem] = [
        EvidenceItem(
            evidence_id="ev-contract-policy-status",
            source_type="contract",
            source_ref=f"{policy.policy_id}#coverage",
            claim=(
                f"Police {policy.policy_id} : garanties={list(policy.coverages)}, "
                f"franchise={policy.deductible_eur:.0f} EUR, dates_valides={in_dates}."
            ),
            confidence=0.98,
            attributes={
                "policy_id": policy.policy_id,
                "coverages": list(policy.coverages),
                "has_collision_coverage": has_collision,
                "within_effective_dates": in_dates,
                "deductible_eur": policy.deductible_eur,
            },
        )
    ]

    selected_clauses: list[str] = []
    if dossier.incident_type == "mechanical_failure":
        selected_clauses.append("C-02")
    else:
        if not has_repair_estimate:
            selected_clauses.append("C-03")
        elif consistency_status == "inconsistent":
            selected_clauses.extend(["C-01", "C-04"])
        else:
            selected_clauses.extend(["C-01", "C-05"])

    for cid in selected_clauses:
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

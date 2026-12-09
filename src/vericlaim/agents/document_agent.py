"""Document specialist agent parsing repair estimates."""

import re
from pathlib import Path
from typing import Any

from vericlaim.schemas import ErrorCode, EvidenceItem
from vericlaim.validation import VeriClaimValidationError

_AMOUNT_RE = re.compile(r"Montant total TTC:\s*(\d+(?:\.\d+)?)\s*EUR", re.IGNORECASE)
_DATE_RE = re.compile(r"Date du devis:\s*(\d{4}-\d{2}-\d{2})", re.IGNORECASE)
_REF_RE = re.compile(r"Reference:\s*([A-Za-z0-9-]+)", re.IGNORECASE)
_ZONE_RE = re.compile(r"Zone:\s*(.+)", re.IGNORECASE)


class DocumentExtractionError(VeriClaimValidationError):
    """Raised when a repair estimate document cannot be parsed."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(ErrorCode.EXTRACTION_FAILED, message, details)


def analyze_document(path: Path) -> list[EvidenceItem]:
    """Parse a repair estimate text document into structured EvidenceItems."""
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise DocumentExtractionError(
            f"Repair estimate document is empty: {path.name}",
            details={"path": str(path)},
        )

    amount_match = _AMOUNT_RE.search(content)
    date_match = _DATE_RE.search(content)
    if not amount_match or not date_match:
        raise DocumentExtractionError(
            f"Could not extract required fields (amount/date) from {path.name}.",
            details={"path": str(path)},
        )

    amount_eur = float(amount_match.group(1))
    estimate_date = date_match.group(1)
    ref_match = _REF_RE.search(content)
    zone_match = _ZONE_RE.search(content)
    reference = ref_match.group(1).strip() if ref_match else "UNKNOWN"
    zone = zone_match.group(1).strip() if zone_match else "non specifiee"

    return [
        EvidenceItem(
            evidence_id="ev-pdf-estimate-amount",
            source_type="pdf",
            source_ref=f"{path.name}#Montant total TTC",
            claim=(
                f"Le devis de reparation ({reference}) indique un montant de "
                f"{amount_eur:.0f} EUR TTC date du {estimate_date}."
            ),
            confidence=0.99,
            attributes={
                "amount_eur": amount_eur,
                "estimate_date": estimate_date,
                "reference": reference,
                "zone": zone,
            },
        )
    ]

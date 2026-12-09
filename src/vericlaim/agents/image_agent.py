"""Image specialist agent inspecting synthetic SVG damage illustrations."""

from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

from vericlaim.schemas import ErrorCode, EvidenceItem
from vericlaim.validation import VeriClaimValidationError


class ImageQualityError(VeriClaimValidationError):
    """Raised when an image attachment is empty, corrupted, or unreadable."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(ErrorCode.LOW_QUALITY, message, details)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "image"


def analyze_image(path: Path) -> list[EvidenceItem]:
    """Analyze an SVG damage image and emit a structured EvidenceItem."""
    if path.stat().st_size == 0:
        raise ImageQualityError(f"Image file is empty: {path.name}", details={"path": str(path)})

    if path.suffix.lower() != ".svg":
        return [
            EvidenceItem(
                evidence_id=f"ev-image-{_slugify(path.stem)}",
                source_type="image",
                source_ref=path.name,
                claim=f"Image raster fournie ({path.name}) prete pour inspection visuelle.",
                confidence=0.75,
                attributes={"format": path.suffix.lower().lstrip("."), "severity": "unknown"},
            )
        ]

    try:
        root = ET.fromstring(path.read_text(encoding="utf-8"))
    except ET.ParseError as exc:
        raise ImageQualityError(
            f"Corrupted or unreadable SVG image: {path.name}",
            details={"path": str(path), "error": str(exc)},
        ) from exc

    texts = [el.text.strip() for el in root.iter() if el.text and el.text.strip()]
    joined = " ".join(texts)
    joined_lower = joined.lower()

    has_red_highlight = "#dc4b4b" in ET.tostring(root, encoding="unicode").lower()
    no_damage = "sans dommage" in joined_lower or "aucun dommage" in joined_lower

    if no_damage and not has_red_highlight:
        severity = "none"
    elif has_red_highlight:
        severity = "moderate"
    else:
        severity = "unknown"

    zone = "non specifiee"
    for t in texts:
        if "zone" in t.lower() and ":" in t:
            zone = t.split(":", 1)[1].strip()
            break

    evidence_id = f"ev-image-{_slugify(path.stem)}"
    summary = joined if joined else f"Illustration {path.name}"
    return [
        EvidenceItem(
            evidence_id=evidence_id,
            source_type="image",
            source_ref=f"{path.name}#svg",
            claim=f"Analyse visuelle de {path.name} : {summary}.",
            confidence=0.9 if severity != "unknown" else 0.7,
            attributes={"zone": zone, "severity": severity, "has_damage_marker": has_red_highlight},
        )
    ]

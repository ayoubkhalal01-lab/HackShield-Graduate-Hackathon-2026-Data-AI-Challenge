"""Explainable fraud aggregator and cross-modal consistency auditor.

Fraud scoring rules (bounded in [0.0, 1.0]):
- Baseline score: 0.05
- +0.40: Repair estimate date is strictly earlier than the declared incident date.
- +0.35: Relative discrepancy between declared amount and repair estimate exceeds 30%.
- +0.15: Collision claim has image attachments, none of which show damage markers.
- Missing repair estimate on a collision claim does NOT increase fraud score;
  per Clause C-03 it marks consistency as 'ambiguous' for human review.
"""

from datetime import datetime
import hashlib
from pathlib import Path
import re
from typing import Literal
import unicodedata

from vericlaim.intake import NormalizedClaimDossier
from vericlaim.schemas import ConsistencyCheck, EvidenceItem, FraudAssessment

_AXIS_GROUPS = (
    ("avant", "arriere"),
    ("gauche", "droite"),
)


def _format_signal(
    rule_id: str,
    contribution: float,
    qualification: Literal["Fait observé", "Signal de suspicion"],
    description: str,
    evidence_ids: list[str],
) -> str:
    """Format an explainable fraud signal with rule ID, score delta, qualification, and real IDs."""
    deduped_ids = list(dict.fromkeys(evidence_ids))
    refs = ", ".join(deduped_ids) if deduped_ids else "aucun Evidence ID disponible"
    return f"[{rule_id}] [+{contribution:.2f}] [{qualification}] {description} (Preuves: {refs})"


def _is_valid_iso_date(value: object) -> bool:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def _extract_iso_date_prefix(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip()[:10]
    return candidate if _is_valid_iso_date(candidate) else None


def _compute_file_sha256(path: Path) -> str | None:
    try:
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    except OSError:
        return None


def _find_duplicate_attachment_groups(
    dossier: NormalizedClaimDossier,
    image_items: list[EvidenceItem],
    estimate_items: list[EvidenceItem],
) -> list[list[str]]:
    """Group attachment Evidence IDs sharing identical binary SHA-256 content."""
    img_iter = iter(image_items)
    pdf_iter = iter(estimate_items)
    by_hash: dict[str, list[str]] = {}

    for attachment in dossier.attachments:
        if attachment.modality == "image":
            ev = next(img_iter, None)
        else:
            ev = next(pdf_iter, None)
        ev_ref = ev.evidence_id if ev is not None else attachment.path.name

        digest = _compute_file_sha256(attachment.path)
        if digest is None:
            continue
        by_hash.setdefault(digest, []).append(ev_ref)

    return [refs for refs in by_hash.values() if len(refs) > 1]


def _normalize_zone_text(zone: object) -> str:
    if not isinstance(zone, str):
        return ""
    stripped = zone.strip().lower()
    if not stripped or stripped == "non specifiee":
        return ""
    decomposed = unicodedata.normalize("NFKD", stripped)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _extract_directional_axes(zone: object) -> set[str]:
    normalized = _normalize_zone_text(zone)
    if not normalized:
        return set()
    tokens = set(re.findall(r"[a-z]+", normalized))
    return {axis for pair in _AXIS_GROUPS for axis in pair if axis in tokens}


def _find_zone_contradictions(
    estimate_items: list[EvidenceItem],
    image_items: list[EvidenceItem],
) -> list[str]:
    """Detect only unambiguous directional oppositions (avant/arriere, gauche/droite)."""
    contradictions: list[str] = []
    for pdf_ev in estimate_items:
        pdf_zone = pdf_ev.attributes.get("zone")
        pdf_axes = _extract_directional_axes(pdf_zone)
        if not pdf_axes:
            continue
        for img_ev in image_items:
            img_zone = img_ev.attributes.get("zone")
            img_axes = _extract_directional_axes(img_zone)
            if not img_axes:
                continue
            for axis_a, axis_b in _AXIS_GROUPS:
                a_vs_b = (
                    axis_a in pdf_axes
                    and axis_b not in pdf_axes
                    and axis_b in img_axes
                    and axis_a not in img_axes
                )
                b_vs_a = (
                    axis_b in pdf_axes
                    and axis_a not in pdf_axes
                    and axis_a in img_axes
                    and axis_b not in img_axes
                )
                if a_vs_b or b_vs_a:
                    contradictions.append(
                        f"Contradiction directionnelle de zone entre {pdf_ev.evidence_id} "
                        f"('{pdf_zone}') et {img_ev.evidence_id} ('{img_zone}')."
                    )
                    break
    return contradictions


def assess_fraud_and_consistency(
    dossier: NormalizedClaimDossier,
    evidences: list[EvidenceItem],
) -> tuple[FraudAssessment, ConsistencyCheck]:
    """Compute explainable fraud score/signals and cross-modal consistency status."""
    score = 0.05
    signals: list[str] = []
    issues: list[str] = []

    form_items = [ev for ev in evidences if ev.source_type == "form"]
    estimate_items = [ev for ev in evidences if ev.source_type == "pdf"]
    image_items = [ev for ev in evidences if ev.source_type == "image"]
    known_ids = {ev.evidence_id for ev in evidences}

    form_date_ids = [
        ev.evidence_id for ev in form_items if "incident_date" in ev.attributes
    ] or [ev.evidence_id for ev in form_items[:1]]
    form_amount_ids = [
        ev.evidence_id for ev in form_items if "estimated_amount_eur" in ev.attributes
    ] or [ev.evidence_id for ev in form_items[:1]]

    if dossier.incident_type == "mechanical_failure":
        signals.append(
            _format_signal(
                "FRD_MECHANICAL_EXCLUSION",
                0.0,
                "Fait observé",
                "Sinistre declare comme panne mecanique (pas de contradiction de devis).",
                form_date_ids,
            )
        )
        return (
            FraudAssessment(score=round(score, 2), signals=signals),
            ConsistencyCheck(status="consistent", issues=[]),
        )

    if image_items and all(ev.attributes.get("severity") == "none" for ev in image_items):
        img_ids = [ev.evidence_id for ev in image_items]
        image_issue = (
            f"Aucune trace de dommage visible sur les images fournies pour une collision "
            f"({', '.join(img_ids)})."
        )
    else:
        image_issue = None

    blurry_ids = [ev.evidence_id for ev in image_items if ev.attributes.get("is_blurry") is True]
    if blurry_ids:
        issues.append(
            f"Qualite visuelle insuffisante : image floue ({', '.join(blurry_ids)}), revue humaine requise."
        )

    if _is_valid_iso_date(dossier.incident_date):
        declared_date = _extract_iso_date_prefix(dossier.declared_at)
        if declared_date is not None and declared_date < dossier.incident_date:
            score += 0.30
            desc = (
                f"Date de declaration ({declared_date}) anterieure a la date du sinistre "
                f"({dossier.incident_date})."
            )
            signals.append(
                _format_signal(
                    "FRD_DECLARED_BEFORE_INCIDENT",
                    0.30,
                    "Fait observé",
                    desc,
                    form_date_ids,
                )
            )
            issues.append(f"Incoherence chronologique ({', '.join(form_date_ids) or 'declaration'}) : {desc}")

        earlier_exif_items = [
            ev
            for ev in image_items
            if _is_valid_iso_date(ev.attributes.get("exif_date"))
            and str(ev.attributes["exif_date"]) < dossier.incident_date
        ]
        if earlier_exif_items:
            score += 0.15
            refs = ", ".join(
                f"{ev.evidence_id} ({ev.attributes['exif_date']})" for ev in earlier_exif_items
            )
            desc = (
                f"Date de prise de vue EXIF anterieure a la date du sinistre "
                f"({dossier.incident_date}) pour {refs}."
            )
            ev_refs = [ev.evidence_id for ev in earlier_exif_items] + form_date_ids
            signals.append(
                _format_signal(
                    "FRD_EXIF_BEFORE_INCIDENT",
                    0.15,
                    "Signal de suspicion",
                    desc,
                    ev_refs,
                )
            )
            issues.append(f"Incoherence temporelle EXIF : {desc}")

    duplicate_groups = _find_duplicate_attachment_groups(dossier, image_items, estimate_items)
    if duplicate_groups:
        score += 0.15
        for group in duplicate_groups:
            real_group_ids = [ev_id for ev_id in group if ev_id in known_ids]
            desc = (
                f"Fichiers binaires identiques (SHA-256) pour {', '.join(real_group_ids or group)}."
            )
            signals.append(
                _format_signal(
                    "FRD_DUPLICATE_ATTACHMENT",
                    0.15,
                    "Signal de suspicion",
                    desc,
                    real_group_ids,
                )
            )
            issues.append(f"Suspicion de duplication : {desc}")

    if not estimate_items:
        issues.append(
            "Devis de reparation manquant pour un sinistre collision (Clause C-03, aucun Evidence ID pdf disponible)."
        )
        if image_issue:
            issues.append(image_issue)
        if not signals:
            signals.append(
                _format_signal(
                    "FRD_MISSING_ESTIMATE",
                    0.0,
                    "Fait observé",
                    "Piece manquante (devis absent) : ne constitue pas un signal de fraude.",
                    form_date_ids + [ev.evidence_id for ev in image_items],
                )
            )
        return (
            FraudAssessment(score=min(1.0, round(score, 2)), signals=signals),
            ConsistencyCheck(status="ambiguous", issues=issues),
        )

    issues.extend(_find_zone_contradictions(estimate_items, image_items))

    if _is_valid_iso_date(dossier.incident_date):
        earlier_estimates = [
            ev
            for ev in estimate_items
            if _is_valid_iso_date(ev.attributes.get("estimate_date"))
            and str(ev.attributes["estimate_date"]) < dossier.incident_date
        ]
        if earlier_estimates:
            score += 0.40
            refs = ", ".join(
                f"{ev.evidence_id} ({ev.attributes['estimate_date']})" for ev in earlier_estimates
            )
            desc = (
                f"Date du devis anterieure a la date du sinistre "
                f"({dossier.incident_date}) pour {refs}."
            )
            ev_refs = [ev.evidence_id for ev in earlier_estimates] + form_date_ids
            signals.append(
                _format_signal(
                    "FRD_ESTIMATE_BEFORE_INCIDENT",
                    0.40,
                    "Fait observé",
                    desc,
                    ev_refs,
                )
            )
            issues.append(f"Incoherence temporelle : {desc}")

    divergent_estimates: list[tuple[EvidenceItem, float]] = []
    for ev in estimate_items:
        est_amount = float(ev.attributes["amount_eur"])
        max_amount = max(dossier.estimated_amount_eur, est_amount, 1.0)
        rel_diff = abs(dossier.estimated_amount_eur - est_amount) / max_amount
        if rel_diff > 0.30:
            divergent_estimates.append((ev, est_amount))

    if divergent_estimates:
        score += 0.35
        refs = ", ".join(f"{ev.evidence_id} ({amt:.0f} EUR)" for ev, amt in divergent_estimates)
        desc = (
            f"Ecart de montant majeur entre montant declare ({dossier.estimated_amount_eur:.0f} EUR) "
            f"et devis {refs}."
        )
        ev_refs = form_amount_ids + [ev.evidence_id for ev, _ in divergent_estimates]
        signals.append(
            _format_signal(
                "FRD_AMOUNT_DISCREPANCY",
                0.35,
                "Fait observé",
                desc,
                ev_refs,
            )
        )
        issues.append(f"Ecart de montant majeur : {desc}")

    if len(estimate_items) >= 2:
        contradictory_pairs: list[str] = []
        conflict_ids: list[str] = []
        for idx, ev_a in enumerate(estimate_items):
            amt_a = float(ev_a.attributes["amount_eur"])
            for ev_b in estimate_items[idx + 1 :]:
                amt_b = float(ev_b.attributes["amount_eur"])
                pair_diff = abs(amt_a - amt_b) / max(amt_a, amt_b, 1.0)
                if pair_diff > 0.30:
                    contradictory_pairs.append(
                        f"{ev_a.evidence_id} ({amt_a:.0f} EUR) vs {ev_b.evidence_id} ({amt_b:.0f} EUR)"
                    )
                    conflict_ids.extend([ev_a.evidence_id, ev_b.evidence_id])
        if contradictory_pairs:
            score += 0.35
            desc = f"Contradiction entre plusieurs devis de reparation : {', '.join(contradictory_pairs)}."
            signals.append(
                _format_signal(
                    "FRD_MULTI_ESTIMATE_CONFLICT",
                    0.35,
                    "Fait observé",
                    desc,
                    conflict_ids,
                )
            )
            issues.append(desc)

    if image_issue:
        score += 0.15
        signals.append(
            _format_signal(
                "FRD_IMAGE_NO_DAMAGE",
                0.15,
                "Signal de suspicion",
                image_issue,
                [ev.evidence_id for ev in image_items] + form_date_ids,
            )
        )
        issues.append(image_issue)

    score = min(1.0, round(score, 2))
    if not signals:
        signals.append(
            _format_signal(
                "FRD_NONE",
                0.0,
                "Fait observé",
                "Aucune incoherence temporelle, documentaire ou financiere detectee.",
                form_date_ids + [ev.evidence_id for ev in estimate_items[:1]],
            )
        )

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

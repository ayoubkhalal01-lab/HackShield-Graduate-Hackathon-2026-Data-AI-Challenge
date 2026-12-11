"""Evaluation harness, perturbation suite, and measured metrics for VeriClaim."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any

from vericlaim.config import SAMPLE_CLAIM_DIR, SYNTHETIC_DATASET_DIR
from vericlaim.intake import ClassifiedAttachment, NormalizedClaimDossier, NormalizedPolicy, load_synthetic_dataset
from vericlaim.orchestrator import run_evidence_pipeline
from vericlaim.referee import arbitrate_blind, to_standard_decision_dict
from vericlaim.validation import VeriClaimValidationError, validate_decision_citations


@dataclass(frozen=True)
class EvaluationCase:
    """Single labeled evaluation case."""

    dossier: NormalizedClaimDossier
    expected_decision: str
    expected_route: str
    expected_high_fraud: bool


def build_perturbed_cases() -> list[EvaluationCase]:
    """Create non-public perturbation cases (distinct from the 4 public synthetic cases)."""
    left_svg = ClassifiedAttachment(
        modality="image",
        path=(SAMPLE_CLAIM_DIR / "damage-left-side.svg").resolve(),
        declared_ref="damage-left-side.svg",
    )
    estimate_txt = ClassifiedAttachment(
        modality="pdf",
        path=(SAMPLE_CLAIM_DIR / "repair-estimate.txt").resolve(),
        declared_ref="repair-estimate.txt",
    )

    # 1. Incident outside policy effective dates -> human_review
    out_of_dates = EvaluationCase(
        dossier=NormalizedClaimDossier(
            claim_id="CLM-PERT-001",
            domain="auto",
            incident_date="2025-12-15",
            incident_type="collision",
            incident_description="Choc lateral hors periode de validite.",
            estimated_amount_eur=1850.0,
            policy=NormalizedPolicy(
                policy_id="POL-PERT-001",
                effective_from="2026-01-01",
                effective_to="2026-12-31",
                coverages=("collision_damage",),
                deductible_eur=300.0,
            ),
            attachments=(left_svg, estimate_txt),
        ),
        expected_decision="undetermined",
        expected_route="human_review",
        expected_high_fraud=False,
    )

    # 2. Estimate lower than deductible -> covered, payout = 0.0
    high_deductible = EvaluationCase(
        dossier=NormalizedClaimDossier(
            claim_id="CLM-PERT-002",
            domain="auto",
            incident_date="2026-11-18",
            incident_type="collision",
            incident_description="Rayure portiere sous franchise.",
            estimated_amount_eur=1850.0,
            policy=NormalizedPolicy(
                policy_id="POL-PERT-002",
                effective_from="2026-01-01",
                effective_to="2026-12-31",
                coverages=("collision_damage",),
                deductible_eur=2000.0,
            ),
            attachments=(left_svg, estimate_txt),
        ),
        expected_decision="covered",
        expected_route="automatic",
        expected_high_fraud=False,
    )

    # 3. Missing repair estimate on collision -> human_review, not fraud
    missing_estimate = EvaluationCase(
        dossier=NormalizedClaimDossier(
            claim_id="CLM-PERT-003",
            domain="auto",
            incident_date="2026-11-22",
            incident_type="collision",
            incident_description="Impact lateral sans devis transmis.",
            estimated_amount_eur=2400.0,
            policy=NormalizedPolicy(
                policy_id="POL-PERT-003",
                effective_from="2026-01-01",
                effective_to="2026-12-31",
                coverages=("collision_damage",),
                deductible_eur=300.0,
            ),
            attachments=(left_svg,),
        ),
        expected_decision="undetermined",
        expected_route="human_review",
        expected_high_fraud=False,
    )

    # 4. Contradictory date and amount -> fraud_review
    fraud_case = EvaluationCase(
        dossier=NormalizedClaimDossier(
            claim_id="CLM-PERT-004",
            domain="auto",
            incident_date="2026-12-01",
            incident_type="collision",
            incident_description="Choc majeur declare apres date du devis.",
            estimated_amount_eur=7500.0,
            policy=NormalizedPolicy(
                policy_id="POL-PERT-004",
                effective_from="2026-01-01",
                effective_to="2026-12-31",
                coverages=("collision_damage",),
                deductible_eur=500.0,
            ),
            attachments=(left_svg, estimate_txt),
        ),
        expected_decision="undetermined",
        expected_route="fraud_review",
        expected_high_fraud=True,
    )

    fixture_dir = Path(tempfile.gettempdir()) / "vericlaim_perturbed_fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)

    devis_date_valid = fixture_dir / "devis-date-valid.txt"
    devis_date_valid.write_text(
        "Reference: DEV-DATE-1\nDate du devis: 2026-11-18\nZone: cote gauche\nMontant total TTC: 1400 EUR\n",
        encoding="utf-8",
    )
    devis_date_early = fixture_dir / "devis-date-early.txt"
    devis_date_early.write_text(
        "Reference: DEV-DATE-2\nDate du devis: 2026-11-10\nZone: cote gauche\nMontant total TTC: 1450 EUR\n",
        encoding="utf-8",
    )

    # 5. Multiple estimates with contradictory dates (one post-incident, one pre-incident) -> human_review
    multi_estimate_dates = EvaluationCase(
        dossier=NormalizedClaimDossier(
            claim_id="CLM-PERT-005",
            domain="auto",
            incident_date="2026-11-17",
            incident_type="collision",
            incident_description="Collision avec deux devis aux dates contradictoires.",
            estimated_amount_eur=1400.0,
            policy=NormalizedPolicy(
                policy_id="POL-PERT-005",
                effective_from="2026-01-01",
                effective_to="2026-12-31",
                coverages=("collision_damage",),
                deductible_eur=300.0,
            ),
            attachments=(
                left_svg,
                ClassifiedAttachment(
                    modality="pdf",
                    path=devis_date_valid.resolve(),
                    declared_ref="devis-date-valid.txt",
                ),
                ClassifiedAttachment(
                    modality="pdf",
                    path=devis_date_early.resolve(),
                    declared_ref="devis-date-early.txt",
                ),
            ),
        ),
        expected_decision="undetermined",
        expected_route="human_review",
        expected_high_fraud=False,
    )

    devis_amt_low = fixture_dir / "devis-amt-low.txt"
    devis_amt_low.write_text(
        "Reference: DEV-AMT-1\nDate du devis: 2026-11-18\nZone: cote gauche\nMontant total TTC: 1400 EUR\n",
        encoding="utf-8",
    )
    devis_amt_high = fixture_dir / "devis-amt-high.txt"
    devis_amt_high.write_text(
        "Reference: DEV-AMT-2\nDate du devis: 2026-11-19\nZone: cote gauche\nMontant total TTC: 3200 EUR\n",
        encoding="utf-8",
    )

    # 6. Multiple estimates with contradictory amounts (>30% gap) -> fraud_review
    multi_estimate_amounts = EvaluationCase(
        dossier=NormalizedClaimDossier(
            claim_id="CLM-PERT-006",
            domain="auto",
            incident_date="2026-11-17",
            incident_type="collision",
            incident_description="Collision avec deux devis aux montants contradictoires.",
            estimated_amount_eur=1400.0,
            policy=NormalizedPolicy(
                policy_id="POL-PERT-006",
                effective_from="2026-01-01",
                effective_to="2026-12-31",
                coverages=("collision_damage",),
                deductible_eur=300.0,
            ),
            attachments=(
                left_svg,
                ClassifiedAttachment(
                    modality="pdf",
                    path=devis_amt_low.resolve(),
                    declared_ref="devis-amt-low.txt",
                ),
                ClassifiedAttachment(
                    modality="pdf",
                    path=devis_amt_high.resolve(),
                    declared_ref="devis-amt-high.txt",
                ),
            ),
        ),
        expected_decision="undetermined",
        expected_route="fraud_review",
        expected_high_fraud=True,
    )

    dup_svg_a = fixture_dir / "photo-dup-a.svg"
    dup_svg_b = fixture_dir / "photo-dup-b.svg"
    left_svg_bytes = left_svg.path.read_bytes()
    dup_svg_a.write_bytes(left_svg_bytes)
    dup_svg_b.write_bytes(left_svg_bytes)

    # 7. Binary-identical attachments under different filenames (suspicion only) -> human_review
    duplicate_attachments = EvaluationCase(
        dossier=NormalizedClaimDossier(
            claim_id="CLM-PERT-007",
            domain="auto",
            incident_date="2026-11-17",
            incident_type="collision",
            incident_description="Collision avec pieces jointes binaires dupliquees.",
            estimated_amount_eur=1850.0,
            policy=NormalizedPolicy(
                policy_id="POL-PERT-007",
                effective_from="2026-01-01",
                effective_to="2026-12-31",
                coverages=("collision_damage",),
                deductible_eur=300.0,
            ),
            attachments=(
                ClassifiedAttachment(
                    modality="image",
                    path=dup_svg_a.resolve(),
                    declared_ref="photo-dup-a.svg",
                ),
                ClassifiedAttachment(
                    modality="image",
                    path=dup_svg_b.resolve(),
                    declared_ref="photo-dup-b.svg",
                ),
                estimate_txt,
            ),
        ),
        expected_decision="undetermined",
        expected_route="human_review",
        expected_high_fraud=False,
    )

    # 8. Claim declared before incident date -> human_review
    declared_before_incident = EvaluationCase(
        dossier=NormalizedClaimDossier(
            claim_id="CLM-PERT-008",
            domain="auto",
            incident_date="2026-11-17",
            incident_type="collision",
            incident_description="Sinistre declare avant sa date de survenance.",
            estimated_amount_eur=1850.0,
            policy=NormalizedPolicy(
                policy_id="POL-PERT-008",
                effective_from="2026-01-01",
                effective_to="2026-12-31",
                coverages=("collision_damage",),
                deductible_eur=300.0,
            ),
            attachments=(left_svg, estimate_txt),
            declared_at="2026-11-15T10:00:00Z",
        ),
        expected_decision="undetermined",
        expected_route="human_review",
        expected_high_fraud=False,
    )

    # 9. Single estimate dated before incident (amount consistent) -> human_review
    estimate_before_incident = EvaluationCase(
        dossier=NormalizedClaimDossier(
            claim_id="CLM-PERT-009",
            domain="auto",
            incident_date="2026-12-01",
            incident_type="collision",
            incident_description="Collision avec devis etabli avant la date du sinistre.",
            estimated_amount_eur=1850.0,
            policy=NormalizedPolicy(
                policy_id="POL-PERT-009",
                effective_from="2026-01-01",
                effective_to="2026-12-31",
                coverages=("collision_damage",),
                deductible_eur=300.0,
            ),
            attachments=(left_svg, estimate_txt),
        ),
        expected_decision="undetermined",
        expected_route="human_review",
        expected_high_fraud=False,
    )

    # 10. Discrepancy > 30% between declared amount and estimate (date consistent) -> human_review
    amount_discrepancy = EvaluationCase(
        dossier=NormalizedClaimDossier(
            claim_id="CLM-PERT-010",
            domain="auto",
            incident_date="2026-11-17",
            incident_type="collision",
            incident_description="Collision avec ecart superieur a 30 pourcent entre montant declare et devis.",
            estimated_amount_eur=3000.0,
            policy=NormalizedPolicy(
                policy_id="POL-PERT-010",
                effective_from="2026-01-01",
                effective_to="2026-12-31",
                coverages=("collision_damage",),
                deductible_eur=300.0,
            ),
            attachments=(left_svg, estimate_txt),
        ),
        expected_decision="undetermined",
        expected_route="human_review",
        expected_high_fraud=False,
    )

    return [
        out_of_dates,
        high_deductible,
        missing_estimate,
        fraud_case,
        multi_estimate_dates,
        multi_estimate_amounts,
        duplicate_attachments,
        declared_before_incident,
        estimate_before_incident,
        amount_discrepancy,
    ]


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


def run_evaluation_suite(include_perturbed: bool = True) -> dict[str, Any]:
    """Run the pipeline on public synthetic cases (and optional perturbed cases) and measure metrics."""
    expected_path = SYNTHETIC_DATASET_DIR / "expected-results.json"
    expected_rows = {row["claim_id"]: row for row in json.loads(expected_path.read_text(encoding="utf-8"))}

    cases: list[EvaluationCase] = []
    for dossier in load_synthetic_dataset(SYNTHETIC_DATASET_DIR):
        exp = expected_rows[dossier.claim_id]
        cases.append(
            EvaluationCase(
                dossier=dossier,
                expected_decision=exp["coverage_decision"],
                expected_route=exp["route"],
                expected_high_fraud=(exp["fraud_risk"] == "high"),
            )
        )

    if include_perturbed:
        cases.extend(build_perturbed_cases())

    latencies_ms: list[float] = []
    decision_matches = 0
    route_matches = 0
    valid_citations = 0
    human_reviews = 0
    agent_failures = 0
    tp = fp = tn = fn = 0
    per_case: list[dict[str, Any]] = []

    for case in cases:
        t0 = time.perf_counter()
        try:
            store = run_evidence_pipeline(case.dossier)
            result = arbitrate_blind(store)
            validate_decision_citations(result.decision, store)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            valid_citations += 1
            if result.coverage_decision == case.expected_decision:
                decision_matches += 1
            if result.route == case.expected_route:
                route_matches += 1
            if result.route != "automatic":
                human_reviews += 1

            pred_high = result.fraud_risk == "high"
            if pred_high and case.expected_high_fraud:
                tp += 1
            elif pred_high and not case.expected_high_fraud:
                fp += 1
            elif not pred_high and not case.expected_high_fraud:
                tn += 1
            else:
                fn += 1

            per_case.append(
                {
                    "claim_id": case.dossier.claim_id,
                    "decision": result.coverage_decision,
                    "expected_decision": case.expected_decision,
                    "route": result.route,
                    "expected_route": case.expected_route,
                    "fraud_risk": result.fraud_risk,
                    "expected_high_fraud": case.expected_high_fraud,
                    "fraud_score": store.fraud.score,
                    "latency_ms": round(elapsed_ms, 3),
                }
            )
        except VeriClaimValidationError:
            agent_failures += 1

    total = len(cases)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "total_cases": total,
        "decision_accuracy": round(decision_matches / total, 4) if total else 0.0,
        "route_accuracy": round(route_matches / total, 4) if total else 0.0,
        "valid_citation_rate": round(valid_citations / total, 4) if total else 0.0,
        "human_review_rate": round(human_reviews / total, 4) if total else 0.0,
        "fraud_metrics": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        },
        "latency_ms": {
            "avg": round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0,
            "p95": round(_percentile(latencies_ms, 0.95), 3),
        },
        "agent_failure_count": agent_failures,
        "estimated_llm_cost_eur_per_claim": 0.0,
        "cases": per_case,
    }


def write_example_decision(output_path: Path) -> dict[str, Any]:
    """Generate results/example-decision.json from CLM-SYN-001."""
    dossiers = {d.claim_id: d for d in load_synthetic_dataset(SYNTHETIC_DATASET_DIR)}
    dossier = dossiers["CLM-SYN-001"]
    store = run_evidence_pipeline(dossier)
    result = arbitrate_blind(store)
    payload = to_standard_decision_dict(result, store)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload

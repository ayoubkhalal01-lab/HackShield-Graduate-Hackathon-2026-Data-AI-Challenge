"""Tests for audit fixes, evaluation metrics, perturbed cases, and standard JSON export."""

from pathlib import Path
from typing import Any

import pytest

from vericlaim.evaluation import run_evaluation_suite, write_example_decision
from vericlaim.intake import load_synthetic_dataset
from vericlaim.config import SYNTHETIC_DATASET_DIR
from vericlaim.orchestrator import run_evidence_pipeline
from vericlaim.referee import (
    MIN_CRITICAL_EVIDENCE_CONFIDENCE,
    arbitrate_blind,
    to_standard_decision_dict,
)
from vericlaim.schemas import ErrorCode, EvidenceStore
from vericlaim.validation import validate_decision_citations


def test_missing_policy_item_triggers_human_review() -> None:
    store = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-NO-POLICY",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-form-incident-date",
                    "source_type": "form",
                    "claim": "Collision le 2026-11-17.",
                    "confidence": 1.0,
                    "attributes": {"incident_type": "collision"},
                }
            ],
            "fraud": {"score": 0.05, "signals": ["RAS"]},
            "consistency": {"status": "consistent", "issues": []},
        }
    )
    result = arbitrate_blind(store)
    assert result.coverage_decision == "undetermined"
    assert result.route == "human_review"
    assert result.fraud_risk == "unknown"
    assert result.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW


def test_image_issue_collected_when_estimate_missing() -> None:
    dossiers = {d.claim_id: d for d in load_synthetic_dataset(SYNTHETIC_DATASET_DIR)}
    store = run_evidence_pipeline(dossiers["CLM-SYN-002"])
    assert store.consistency.status == "ambiguous"
    assert len(store.consistency.issues) == 2
    assert any("Devis de reparation manquant" in issue for issue in store.consistency.issues)
    assert any("Aucune trace de dommage visible" in issue for issue in store.consistency.issues)
    assert store.fraud.score == 0.05


def test_evaluation_suite_synthetic_and_perturbed() -> None:
    report = run_evaluation_suite(include_perturbed=True)
    assert report["total_cases"] == 14
    assert report["decision_accuracy"] == 1.0
    assert report["route_accuracy"] == 1.0
    assert report["valid_citation_rate"] == 1.0
    assert report["human_review_rate"] == round(11 / 14, 4)
    assert report["agent_failure_count"] == 0
    assert report["fraud_metrics"]["precision"] == 1.0
    assert report["fraud_metrics"]["recall"] == 1.0
    assert report["fraud_metrics"]["f1"] == 1.0
    assert report["fraud_metrics"]["confusion_matrix"] == {"tp": 3, "fp": 0, "tn": 11, "fn": 0}
    assert report["latency_ms"]["avg"] >= 0.0
    assert report["latency_ms"]["p95"] >= report["latency_ms"]["avg"]


def test_perturbed_fraud_and_suspicion_scenarios_and_reproducibility() -> None:
    report_1 = run_evaluation_suite(include_perturbed=True)
    report_2 = run_evaluation_suite(include_perturbed=True)

    by_id = {row["claim_id"]: row for row in report_1["cases"]}
    expected_perturbed = {
        "CLM-PERT-005": ("undetermined", "human_review", False, 0.45),
        "CLM-PERT-006": ("undetermined", "fraud_review", True, 0.75),
        "CLM-PERT-007": ("undetermined", "human_review", False, 0.2),
        "CLM-PERT-008": ("undetermined", "human_review", False, 0.35),
        "CLM-PERT-009": ("undetermined", "human_review", False, 0.45),
        "CLM-PERT-010": ("undetermined", "human_review", False, 0.4),
    }
    for claim_id, (exp_dec, exp_route, exp_high, exp_score) in expected_perturbed.items():
        row = by_id[claim_id]
        assert row["decision"] == exp_dec
        assert row["route"] == exp_route
        assert row["expected_high_fraud"] is exp_high
        assert row["fraud_score"] == exp_score

    # Reproducibility check across runs (excluding wall-clock latency)
    for r1, r2 in zip(report_1["cases"], report_2["cases"], strict=True):
        assert r1["claim_id"] == r2["claim_id"]
        assert r1["decision"] == r2["decision"]
        assert r1["route"] == r2["route"]
        assert r1["fraud_risk"] == r2["fraud_risk"]
        assert r1["fraud_score"] == r2["fraud_score"]


def test_standard_decision_export_and_file_write(tmp_path: Path) -> None:
    dossiers = {d.claim_id: d for d in load_synthetic_dataset(SYNTHETIC_DATASET_DIR)}
    store = run_evidence_pipeline(dossiers["CLM-SYN-001"])
    result = arbitrate_blind(store)
    standard = to_standard_decision_dict(result, store)

    assert standard["claim_id"] == "CLM-SYN-001"
    assert standard["decision"] == "covered"
    assert standard["route"] == "automatic"
    assert standard["eligible_amount_eur"] == 1550.0
    assert standard["needs_human_review"] is False
    assert "C-01" in standard["citations"]
    assert "C-05" in standard["citations"]

    out_file = tmp_path / "example-decision.json"
    written = write_example_decision(out_file)
    assert out_file.exists()
    assert written["claim_id"] == "CLM-SYN-001"


def _make_valid_store(
    *,
    claim_id: str = "CLM-GUARD-001",
    form_confidence: float = 1.0,
    pdf_confidence: float = 0.99,
    policy_confidence: float = 0.98,
    clause_confidence: float = 0.97,
    amount_eur: Any = 1850.0,
    include_amount: bool = True,
    deductible_eur: Any = 300.0,
    include_form: bool = True,
    include_pdf: bool = True,
) -> EvidenceStore:
    evidences: list[dict[str, Any]] = []
    if include_form:
        evidences.append(
            {
                "evidence_id": "ev-form-incident-date",
                "source_type": "form",
                "claim": "Collision le 2026-11-17.",
                "confidence": form_confidence,
                "attributes": {"incident_type": "collision"},
            }
        )
    if include_pdf:
        pdf_attrs: dict[str, Any] = {}
        if include_amount:
            pdf_attrs["amount_eur"] = amount_eur
        evidences.append(
            {
                "evidence_id": "ev-pdf-repair-estimate",
                "source_type": "pdf",
                "claim": "Devis de reparation.",
                "confidence": pdf_confidence,
                "attributes": pdf_attrs,
            }
        )
    evidences.extend(
        [
            {
                "evidence_id": "ev-contract-policy-status",
                "source_type": "contract",
                "claim": "Police active.",
                "confidence": policy_confidence,
                "attributes": {
                    "has_applicable_coverage": True,
                    "within_effective_dates": True,
                    "deductible_eur": deductible_eur,
                },
            },
            {
                "evidence_id": "ev-contract-c-01",
                "source_type": "contract",
                "claim": "Clause C-01",
                "confidence": clause_confidence,
                "attributes": {"clause_id": "C-01"},
            },
            {
                "evidence_id": "ev-contract-c-05",
                "source_type": "contract",
                "claim": "Clause C-05",
                "confidence": clause_confidence,
                "attributes": {"clause_id": "C-05"},
            },
        ]
    )
    return EvidenceStore.model_validate(
        {
            "claim_id": claim_id,
            "domain": "auto",
            "evidences": evidences,
            "fraud": {"score": 0.05, "signals": ["RAS"]},
            "consistency": {"status": "consistent", "issues": []},
        }
    )


def test_missing_amount_eur_routes_to_human_review() -> None:
    store = _make_valid_store(claim_id="CLM-NO-AMT", include_amount=False)
    result = arbitrate_blind(store)
    assert result.coverage_decision == "undetermined"
    assert result.route == "human_review"
    assert result.eligible_payout_eur is None
    assert result.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW
    validate_decision_citations(result.decision, store)


@pytest.mark.parametrize(
    "bad_amount",
    [None, "not-a-number", -100.0, float("nan"), float("inf"), float("-inf"), True],
)
def test_invalid_amount_eur_routes_to_human_review_without_crash(bad_amount: Any) -> None:
    store = _make_valid_store(claim_id="CLM-BAD-AMT", amount_eur=bad_amount)
    result = arbitrate_blind(store)
    assert result.coverage_decision == "undetermined"
    assert result.route == "human_review"
    assert result.eligible_payout_eur is None
    assert result.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW
    validate_decision_citations(result.decision, store)


@pytest.mark.parametrize(
    "bad_deductible",
    [None, "abc", -50.0, float("nan"), float("inf"), float("-inf"), True],
)
def test_invalid_deductible_eur_routes_to_human_review_without_crash(bad_deductible: Any) -> None:
    store = _make_valid_store(claim_id="CLM-BAD-DED", deductible_eur=bad_deductible)
    result = arbitrate_blind(store)
    assert result.coverage_decision == "undetermined"
    assert result.route == "human_review"
    assert result.eligible_payout_eur is None
    assert result.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW
    validate_decision_citations(result.decision, store)


def test_insufficient_evidence_empty_form_pdf_or_evidences_routes_to_human_review() -> None:
    store_no_form = _make_valid_store(claim_id="CLM-NO-FORM", include_form=False)
    res_no_form = arbitrate_blind(store_no_form)
    assert res_no_form.coverage_decision == "undetermined"
    assert res_no_form.route == "human_review"
    assert res_no_form.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW
    validate_decision_citations(res_no_form.decision, store_no_form)

    store_no_pdf = _make_valid_store(claim_id="CLM-NO-PDF", include_pdf=False)
    res_no_pdf = arbitrate_blind(store_no_pdf)
    assert res_no_pdf.coverage_decision == "undetermined"
    assert res_no_pdf.route == "human_review"
    assert res_no_pdf.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW
    validate_decision_citations(res_no_pdf.decision, store_no_pdf)

    store_empty = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-EMPTY-EV",
            "domain": "auto",
            "evidences": [],
            "fraud": {"score": 0.05, "signals": []},
            "consistency": {"status": "consistent", "issues": []},
        }
    )
    res_empty = arbitrate_blind(store_empty)
    assert res_empty.coverage_decision == "undetermined"
    assert res_empty.route == "human_review"
    assert res_empty.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW
    assert res_empty.decision.citations == []
    validate_decision_citations(res_empty.decision, store_empty)
    standard = to_standard_decision_dict(res_empty, store_empty)
    assert standard["confidence"] == 0.0
    assert standard["needs_human_review"] is True


def test_low_confidence_on_form_or_estimate_triggers_human_review_and_is_not_masked_by_clauses() -> None:
    assert MIN_CRITICAL_EVIDENCE_CONFIDENCE == 0.70

    store_low_form = _make_valid_store(claim_id="CLM-LOW-FORM", form_confidence=0.45)
    res_low_form = arbitrate_blind(store_low_form)
    assert res_low_form.coverage_decision == "undetermined"
    assert res_low_form.route == "human_review"
    assert res_low_form.eligible_payout_eur is None
    assert res_low_form.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW
    validate_decision_citations(res_low_form.decision, store_low_form)
    std_low_form = to_standard_decision_dict(res_low_form, store_low_form)
    assert std_low_form["confidence"] <= 0.45

    store_low_pdf = _make_valid_store(
        claim_id="CLM-LOW-PDF",
        pdf_confidence=0.40,
        policy_confidence=0.99,
        clause_confidence=0.99,
    )
    res_low_pdf = arbitrate_blind(store_low_pdf)
    assert res_low_pdf.coverage_decision == "undetermined"
    assert res_low_pdf.route == "human_review"
    assert res_low_pdf.eligible_payout_eur is None
    assert res_low_pdf.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW
    validate_decision_citations(res_low_pdf.decision, store_low_pdf)
    std_low_pdf = to_standard_decision_dict(res_low_pdf, store_low_pdf)
    assert std_low_pdf["confidence"] <= 0.40
    assert std_low_pdf["needs_human_review"] is True


def test_contextual_fraud_review_rationale_and_citations_from_multiple_signals() -> None:
    store = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-EXPL-FRAUD",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-form-incident-date",
                    "source_type": "form",
                    "claim": "Collision le 2026-12-01.",
                    "confidence": 1.0,
                    "attributes": {"incident_type": "collision"},
                },
                {
                    "evidence_id": "ev-image-photo-exif",
                    "source_type": "image",
                    "claim": "Photo avec EXIF anterieur.",
                    "confidence": 0.75,
                    "attributes": {"exif_date": "2026-10-15"},
                },
                {
                    "evidence_id": "ev-pdf-devis-suspect",
                    "source_type": "pdf",
                    "claim": "Devis 3000 EUR.",
                    "confidence": 0.99,
                    "attributes": {"amount_eur": 3000.0},
                },
                {
                    "evidence_id": "ev-contract-policy-status",
                    "source_type": "contract",
                    "claim": "Police active.",
                    "confidence": 0.98,
                    "attributes": {
                        "has_applicable_coverage": True,
                        "within_effective_dates": True,
                        "deductible_eur": 300.0,
                    },
                },
                {
                    "evidence_id": "ev-contract-c-01",
                    "source_type": "contract",
                    "claim": "Clause C-01",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-01"},
                },
                {
                    "evidence_id": "ev-contract-c-04",
                    "source_type": "contract",
                    "claim": "Clause C-04",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-04"},
                },
            ],
            "fraud": {
                "score": 0.55,
                "signals": [
                    "[FRD_AMOUNT_DISCREPANCY] [+0.35] [Fait observé] Ecart majeur (Preuves: ev-form-incident-date, ev-pdf-devis-suspect)",
                    "[FRD_EXIF_BEFORE_INCIDENT] [+0.15] [Signal de suspicion] EXIF anterieur (Preuves: ev-image-photo-exif)",
                ],
            },
            "consistency": {"status": "inconsistent", "issues": ["Ecart majeur", "EXIF anterieur"]},
        }
    )
    result = arbitrate_blind(store)
    assert result.route == "fraud_review"
    assert result.coverage_decision == "undetermined"
    assert "Faits observes" in result.decision.rationale
    assert "Signaux de suspicion" in result.decision.rationale
    assert "FRD_AMOUNT_DISCREPANCY" in result.decision.rationale
    assert "FRD_EXIF_BEFORE_INCIDENT" in result.decision.rationale
    cited = {ev_id for c in result.decision.citations for ev_id in c.evidence_ids}
    assert {"ev-form-incident-date", "ev-pdf-devis-suspect", "ev-image-photo-exif", "ev-contract-c-04"} <= cited
    validate_decision_citations(result.decision, store)


def test_isolated_suspicion_blurry_image_and_document_contradiction_in_human_review() -> None:
    # 1. Isolated suspicion -> human_review, never presented as confirmed fraud
    store_susp = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-EXPL-SUSP",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-form-incident-date",
                    "source_type": "form",
                    "claim": "Collision.",
                    "confidence": 1.0,
                    "attributes": {"incident_type": "collision"},
                },
                {
                    "evidence_id": "ev-image-dup-a",
                    "source_type": "image",
                    "claim": "Photo A",
                    "confidence": 0.9,
                },
                {
                    "evidence_id": "ev-image-dup-b",
                    "source_type": "image",
                    "claim": "Photo B",
                    "confidence": 0.9,
                },
                {
                    "evidence_id": "ev-pdf-devis",
                    "source_type": "pdf",
                    "claim": "Devis 1850 EUR.",
                    "confidence": 0.99,
                    "attributes": {"amount_eur": 1850.0},
                },
                {
                    "evidence_id": "ev-contract-policy-status",
                    "source_type": "contract",
                    "claim": "Police active.",
                    "confidence": 0.98,
                    "attributes": {"has_applicable_coverage": True, "within_effective_dates": True, "deductible_eur": 300.0},
                },
                {
                    "evidence_id": "ev-contract-c-03",
                    "source_type": "contract",
                    "claim": "Clause C-03",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-03"},
                },
            ],
            "fraud": {
                "score": 0.20,
                "signals": [
                    "[FRD_DUPLICATE_ATTACHMENT] [+0.15] [Signal de suspicion] Fichiers identiques (Preuves: ev-image-dup-a, ev-image-dup-b)"
                ],
            },
            "consistency": {"status": "ambiguous", "issues": ["Suspicion de duplication : ev-image-dup-a, ev-image-dup-b"]},
        }
    )
    res_susp = arbitrate_blind(store_susp)
    assert res_susp.route == "human_review"
    assert res_susp.fraud_risk != "high"
    assert "non confirme comme fraude" in res_susp.decision.rationale
    cited_susp = {ev_id for c in res_susp.decision.citations for ev_id in c.evidence_ids}
    assert {"ev-image-dup-a", "ev-image-dup-b", "ev-contract-c-03"} <= cited_susp
    validate_decision_citations(res_susp.decision, store_susp)

    # 2. Blurry image -> quality issue distinguished and image cited
    store_blur = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-EXPL-BLUR",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-form-incident-date",
                    "source_type": "form",
                    "claim": "Collision.",
                    "confidence": 1.0,
                    "attributes": {"incident_type": "collision"},
                },
                {
                    "evidence_id": "ev-image-photo-floue",
                    "source_type": "image",
                    "claim": "Photo floue.",
                    "confidence": 0.55,
                },
                {
                    "evidence_id": "ev-pdf-devis",
                    "source_type": "pdf",
                    "claim": "Devis 1400 EUR.",
                    "confidence": 0.99,
                    "attributes": {"amount_eur": 1400.0},
                },
                {
                    "evidence_id": "ev-contract-policy-status",
                    "source_type": "contract",
                    "claim": "Police active.",
                    "confidence": 0.98,
                    "attributes": {"has_applicable_coverage": True, "within_effective_dates": True, "deductible_eur": 200.0},
                },
                {
                    "evidence_id": "ev-contract-c-03",
                    "source_type": "contract",
                    "claim": "Clause C-03",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-03"},
                },
            ],
            "fraud": {"score": 0.05, "signals": ["[FRD_NONE] [+0.00] [Fait observé] RAS"]},
            "consistency": {
                "status": "ambiguous",
                "issues": ["Qualite visuelle insuffisante : image floue (ev-image-photo-floue), revue humaine requise."],
            },
        }
    )
    res_blur = arbitrate_blind(store_blur)
    assert res_blur.route == "human_review"
    assert "qualite documentaire" in res_blur.decision.rationale.lower()
    assert "ev-image-photo-floue" in res_blur.decision.rationale
    cited_blur = {ev_id for c in res_blur.decision.citations for ev_id in c.evidence_ids}
    assert "ev-image-photo-floue" in cited_blur
    validate_decision_citations(res_blur.decision, store_blur)

    # 3. Document contradiction -> contradiction distinguished and both documents cited
    store_contra = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-EXPL-CONTRA",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-form-incident-date",
                    "source_type": "form",
                    "claim": "Collision.",
                    "confidence": 1.0,
                    "attributes": {"incident_type": "collision"},
                },
                {
                    "evidence_id": "ev-image-zone-avant",
                    "source_type": "image",
                    "claim": "Zone avant.",
                    "confidence": 0.9,
                },
                {
                    "evidence_id": "ev-pdf-devis-arriere",
                    "source_type": "pdf",
                    "claim": "Zone arriere.",
                    "confidence": 0.99,
                    "attributes": {"amount_eur": 1400.0},
                },
                {
                    "evidence_id": "ev-contract-policy-status",
                    "source_type": "contract",
                    "claim": "Police active.",
                    "confidence": 0.98,
                    "attributes": {"has_applicable_coverage": True, "within_effective_dates": True, "deductible_eur": 200.0},
                },
                {
                    "evidence_id": "ev-contract-c-03",
                    "source_type": "contract",
                    "claim": "Clause C-03",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-03"},
                },
            ],
            "fraud": {"score": 0.05, "signals": ["[FRD_NONE] [+0.00] [Fait observé] RAS"]},
            "consistency": {
                "status": "ambiguous",
                "issues": ["Contradiction directionnelle de zone entre ev-pdf-devis-arriere ('arriere') et ev-image-zone-avant ('avant')."],
            },
        }
    )
    res_contra = arbitrate_blind(store_contra)
    assert res_contra.route == "human_review"
    assert "Contradiction a verifier" in res_contra.decision.rationale
    cited_contra = {ev_id for c in res_contra.decision.citations for ev_id in c.evidence_ids}
    assert {"ev-pdf-devis-arriere", "ev-image-zone-avant"} <= cited_contra
    validate_decision_citations(res_contra.decision, store_contra)


def test_not_covered_targets_c02_and_covered_cites_c01_c05_with_multi_estimate_rule() -> None:
    # 1. not_covered targets C-02 even if other clauses exist in store
    store_nc = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-EXPL-NC",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-form-incident-date",
                    "source_type": "form",
                    "claim": "Panne mecanique.",
                    "confidence": 1.0,
                    "attributes": {"incident_type": "mechanical_failure"},
                },
                {
                    "evidence_id": "ev-contract-policy-status",
                    "source_type": "contract",
                    "claim": "Police active.",
                    "confidence": 0.98,
                    "attributes": {"has_applicable_coverage": True, "within_effective_dates": True, "deductible_eur": 300.0},
                },
                {
                    "evidence_id": "ev-contract-c-01",
                    "source_type": "contract",
                    "claim": "Clause C-01",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-01"},
                },
                {
                    "evidence_id": "ev-contract-c-02",
                    "source_type": "contract",
                    "claim": "Clause C-02",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-02"},
                },
            ],
            "fraud": {"score": 0.05, "signals": ["RAS"]},
            "consistency": {"status": "consistent", "issues": []},
        }
    )
    res_nc = arbitrate_blind(store_nc)
    assert res_nc.coverage_decision == "not_covered"
    assert res_nc.route == "automatic"
    cited_nc = {ev_id for c in res_nc.decision.citations for ev_id in c.evidence_ids}
    assert "ev-contract-c-02" in cited_nc
    assert "ev-contract-c-01" not in cited_nc
    assert "ev-contract-policy-status" in cited_nc
    validate_decision_citations(res_nc.decision, store_nc)

    # 2. covered with multiple coherent estimates selects lowest conservative amount and explains rule
    store_multi = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-EXPL-MULTI",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-form-incident-date",
                    "source_type": "form",
                    "claim": "Collision.",
                    "confidence": 1.0,
                    "attributes": {"incident_type": "collision"},
                },
                {
                    "evidence_id": "ev-pdf-devis-haut",
                    "source_type": "pdf",
                    "claim": "Devis 1500 EUR.",
                    "confidence": 0.99,
                    "attributes": {"amount_eur": 1500.0},
                },
                {
                    "evidence_id": "ev-pdf-devis-bas",
                    "source_type": "pdf",
                    "claim": "Devis 1400 EUR.",
                    "confidence": 0.99,
                    "attributes": {"amount_eur": 1400.0},
                },
                {
                    "evidence_id": "ev-contract-policy-status",
                    "source_type": "contract",
                    "claim": "Police active.",
                    "confidence": 0.98,
                    "attributes": {
                        "has_applicable_coverage": True,
                        "applicable_coverage": "collision_damage",
                        "within_effective_dates": True,
                        "deductible_eur": 300.0,
                    },
                },
                {
                    "evidence_id": "ev-contract-c-01",
                    "source_type": "contract",
                    "claim": "Clause C-01",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-01"},
                },
                {
                    "evidence_id": "ev-contract-c-05",
                    "source_type": "contract",
                    "claim": "Clause C-05",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-05"},
                },
            ],
            "fraud": {"score": 0.05, "signals": ["RAS"]},
            "consistency": {"status": "consistent", "issues": []},
        }
    )
    res_multi = arbitrate_blind(store_multi)
    assert res_multi.coverage_decision == "covered"
    assert res_multi.route == "automatic"
    assert res_multi.eligible_payout_eur == 1100.0
    assert "Regle multi-devis appliquee" in res_multi.decision.rationale
    assert "ev-pdf-devis-bas : 1400 EUR" in res_multi.decision.rationale
    assert "ev-pdf-devis-haut (1500 EUR)" in res_multi.decision.rationale
    cited_multi = {ev_id for c in res_multi.decision.citations for ev_id in c.evidence_ids}
    assert {"ev-form-incident-date", "ev-pdf-devis-bas", "ev-pdf-devis-haut", "ev-contract-c-01", "ev-contract-c-05"} <= cited_multi
    validate_decision_citations(res_multi.decision, store_multi)


def test_mixed_exclusion_and_fraud_prioritizes_fraud_review_without_hiding_signals() -> None:
    store = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-MIX-FRAUD-EXCL",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-form-incident-date",
                    "source_type": "form",
                    "claim": "Vol declare hors garantie.",
                    "confidence": 1.0,
                    "attributes": {"incident_type": "theft"},
                },
                {
                    "evidence_id": "ev-pdf-devis-suspect",
                    "source_type": "pdf",
                    "claim": "Devis anterieur 4500 EUR.",
                    "confidence": 0.99,
                    "attributes": {"amount_eur": 4500.0},
                },
                {
                    "evidence_id": "ev-contract-policy-status",
                    "source_type": "contract",
                    "claim": "Police collision uniquement.",
                    "confidence": 0.98,
                    "attributes": {
                        "has_applicable_coverage": False,
                        "applicable_coverage": "theft",
                        "within_effective_dates": True,
                        "deductible_eur": 300.0,
                    },
                },
                {
                    "evidence_id": "ev-contract-c-02",
                    "source_type": "contract",
                    "claim": "Clause C-02",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-02"},
                },
                {
                    "evidence_id": "ev-contract-c-04",
                    "source_type": "contract",
                    "claim": "Clause C-04",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-04"},
                },
            ],
            "fraud": {
                "score": 0.80,
                "signals": [
                    "[FRD_ESTIMATE_BEFORE_INCIDENT] [+0.40] [Fait observé] Devis anterieur (Preuves: ev-pdf-devis-suspect, ev-form-incident-date)",
                    "[FRD_AMOUNT_DISCREPANCY] [+0.35] [Fait observé] Ecart > 30% (Preuves: ev-form-incident-date, ev-pdf-devis-suspect)",
                ],
            },
            "consistency": {"status": "inconsistent", "issues": ["Devis anterieur", "Ecart > 30%"]},
        }
    )
    result = arbitrate_blind(store)
    assert result.coverage_decision == "undetermined"
    assert result.route == "fraud_review"
    assert result.fraud_risk == "high"
    assert result.eligible_payout_eur is None
    assert "FRD_ESTIMATE_BEFORE_INCIDENT" in result.decision.rationale
    assert "FRD_AMOUNT_DISCREPANCY" in result.decision.rationale
    assert "Clause C-02" in result.decision.rationale
    cited = {ev_id for c in result.decision.citations for ev_id in c.evidence_ids}
    assert {"ev-form-incident-date", "ev-pdf-devis-suspect", "ev-contract-c-04"} <= cited
    validate_decision_citations(result.decision, store)

    exported = to_standard_decision_dict(result, store)
    assert exported["decision"] == "undetermined"
    assert exported["route"] == "fraud_review"
    assert exported["needs_human_review"] is True
    assert exported["eligible_amount_eur"] is None


def test_pure_exclusion_never_flagged_as_fraud_and_suspicion_or_contradiction_with_exclusion_stays_safe() -> None:
    # 1. Pure exclusion -> not_covered / automatic / fraud_risk=low
    store_pure = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-EXCL-PURE",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-form-incident-date",
                    "source_type": "form",
                    "claim": "Vol declare.",
                    "confidence": 1.0,
                    "attributes": {"incident_type": "theft"},
                },
                {
                    "evidence_id": "ev-contract-policy-status",
                    "source_type": "contract",
                    "claim": "Police collision uniquement.",
                    "confidence": 0.98,
                    "attributes": {
                        "has_applicable_coverage": False,
                        "applicable_coverage": "theft",
                        "within_effective_dates": True,
                        "deductible_eur": 300.0,
                    },
                },
                {
                    "evidence_id": "ev-contract-c-02",
                    "source_type": "contract",
                    "claim": "Clause C-02",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-02"},
                },
            ],
            "fraud": {"score": 0.05, "signals": ["RAS"]},
            "consistency": {"status": "consistent", "issues": []},
        }
    )
    res_pure = arbitrate_blind(store_pure)
    assert res_pure.coverage_decision == "not_covered"
    assert res_pure.route == "automatic"
    assert res_pure.fraud_risk == "low"
    assert res_pure.eligible_payout_eur is None
    assert "fraude" not in res_pure.decision.rationale.lower()
    validate_decision_citations(res_pure.decision, store_pure)

    # 2. Simple suspicion + exclusion -> never confirmed fraud (fraud_risk != high), routes to human_review when ambiguous
    store_susp_excl = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-MIX-SUSP-EXCL",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-form-incident-date",
                    "source_type": "form",
                    "claim": "Vol declare.",
                    "confidence": 1.0,
                    "attributes": {"incident_type": "theft"},
                },
                {
                    "evidence_id": "ev-image-dup-a",
                    "source_type": "image",
                    "claim": "Photo A",
                    "confidence": 0.9,
                },
                {
                    "evidence_id": "ev-image-dup-b",
                    "source_type": "image",
                    "claim": "Photo B",
                    "confidence": 0.9,
                },
                {
                    "evidence_id": "ev-contract-policy-status",
                    "source_type": "contract",
                    "claim": "Police collision uniquement.",
                    "confidence": 0.98,
                    "attributes": {
                        "has_applicable_coverage": False,
                        "applicable_coverage": "theft",
                        "within_effective_dates": True,
                        "deductible_eur": 300.0,
                    },
                },
                {
                    "evidence_id": "ev-contract-c-02",
                    "source_type": "contract",
                    "claim": "Clause C-02",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-02"},
                },
                {
                    "evidence_id": "ev-contract-c-03",
                    "source_type": "contract",
                    "claim": "Clause C-03",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-03"},
                },
            ],
            "fraud": {
                "score": 0.20,
                "signals": [
                    "[FRD_DUPLICATE_ATTACHMENT] [+0.15] [Signal de suspicion] Fichiers identiques (Preuves: ev-image-dup-a, ev-image-dup-b)"
                ],
            },
            "consistency": {"status": "ambiguous", "issues": ["Suspicion de duplication : ev-image-dup-a, ev-image-dup-b"]},
        }
    )
    res_susp = arbitrate_blind(store_susp_excl)
    assert res_susp.coverage_decision == "undetermined"
    assert res_susp.route == "human_review"
    assert res_susp.fraud_risk != "high"
    assert "non confirme comme fraude" in res_susp.decision.rationale
    validate_decision_citations(res_susp.decision, store_susp_excl)

    # 3. Contradictory documents + exclusion -> human_review
    store_contra_excl = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-MIX-CONTRA-EXCL",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-form-incident-date",
                    "source_type": "form",
                    "claim": "Vol declare.",
                    "confidence": 1.0,
                    "attributes": {"incident_type": "theft"},
                },
                {
                    "evidence_id": "ev-image-zone-avant",
                    "source_type": "image",
                    "claim": "Zone avant.",
                    "confidence": 0.9,
                },
                {
                    "evidence_id": "ev-pdf-devis-arriere",
                    "source_type": "pdf",
                    "claim": "Zone arriere.",
                    "confidence": 0.99,
                    "attributes": {"amount_eur": 1200.0},
                },
                {
                    "evidence_id": "ev-contract-policy-status",
                    "source_type": "contract",
                    "claim": "Police collision uniquement.",
                    "confidence": 0.98,
                    "attributes": {
                        "has_applicable_coverage": False,
                        "applicable_coverage": "theft",
                        "within_effective_dates": True,
                        "deductible_eur": 300.0,
                    },
                },
                {
                    "evidence_id": "ev-contract-c-03",
                    "source_type": "contract",
                    "claim": "Clause C-03",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-03"},
                },
            ],
            "fraud": {"score": 0.05, "signals": ["RAS"]},
            "consistency": {
                "status": "ambiguous",
                "issues": ["Contradiction directionnelle de zone entre ev-pdf-devis-arriere et ev-image-zone-avant."],
            },
        }
    )
    res_contra = arbitrate_blind(store_contra_excl)
    assert res_contra.coverage_decision == "undetermined"
    assert res_contra.route == "human_review"
    assert res_contra.fraud_risk == "unknown"
    validate_decision_citations(res_contra.decision, store_contra_excl)


def test_insufficient_critical_evidence_with_exclusion_routes_to_human_review() -> None:
    store = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-MIX-NO-FORM-EXCL",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-contract-policy-status",
                    "source_type": "contract",
                    "claim": "Police collision uniquement.",
                    "confidence": 0.98,
                    "attributes": {
                        "has_applicable_coverage": False,
                        "within_effective_dates": True,
                        "deductible_eur": 300.0,
                    },
                },
                {
                    "evidence_id": "ev-contract-c-02",
                    "source_type": "contract",
                    "claim": "Clause C-02",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-02"},
                },
            ],
            "fraud": {"score": 0.05, "signals": ["RAS"]},
            "consistency": {"status": "consistent", "issues": []},
        }
    )
    result = arbitrate_blind(store)
    assert result.coverage_decision == "undetermined"
    assert result.route == "human_review"
    assert result.eligible_payout_eur is None
    assert result.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW
    validate_decision_citations(result.decision, store)

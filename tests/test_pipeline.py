"""Unit and end-to-end tests for the VeriClaim STEP 3 pipeline."""

import json
from pathlib import Path

import pytest

from vericlaim.agents.document_agent import DocumentExtractionError, analyze_document
from vericlaim.agents.image_agent import ImageQualityError, analyze_image
from vericlaim.config import SAMPLE_CLAIM_DIR, SYNTHETIC_DATASET_DIR
from vericlaim.intake import IntakeError, load_sample_claim, load_synthetic_dataset, normalize_claim_dict
from vericlaim.orchestrator import run_evidence_pipeline
from vericlaim.referee import arbitrate_blind
from vericlaim.schemas import ErrorCode, EvidenceStore
from vericlaim.validation import validate_decision_citations


def test_sample_claim_demo_end_to_end() -> None:
    dossier = load_sample_claim(SAMPLE_CLAIM_DIR)
    store = run_evidence_pipeline(dossier)
    result = arbitrate_blind(store)

    assert store.claim_id == "CLM-DEMO-001"
    assert store.consistency.status == "consistent"
    assert store.fraud.score < 0.2
    assert result.coverage_decision == "covered"
    assert result.route == "automatic"
    assert result.fraud_risk == "low"
    assert result.eligible_payout_eur == 1550.0
    assert set(result.required_citations) == {"C-01", "C-05"}
    validate_decision_citations(result.decision, store)


def test_synthetic_dataset_matches_expected_results() -> None:
    expected_path = SYNTHETIC_DATASET_DIR / "expected-results.json"
    expected_rows = {row["claim_id"]: row for row in json.loads(expected_path.read_text(encoding="utf-8"))}

    dossiers = load_synthetic_dataset(SYNTHETIC_DATASET_DIR)
    assert len(dossiers) == 4

    for dossier in dossiers:
        store = run_evidence_pipeline(dossier)
        result = arbitrate_blind(store)
        expected = expected_rows[dossier.claim_id]

        assert result.coverage_decision == expected["coverage_decision"]
        assert result.route == expected["route"]
        assert result.fraud_risk == expected["fraud_risk"]
        assert list(result.required_citations) == expected["required_citations"]
        validate_decision_citations(result.decision, store)


def test_missing_evidence_is_not_classified_as_fraud() -> None:
    dossiers = {d.claim_id: d for d in load_synthetic_dataset(SYNTHETIC_DATASET_DIR)}
    store = run_evidence_pipeline(dossiers["CLM-SYN-002"])
    result = arbitrate_blind(store)

    assert store.fraud.score < 0.20
    assert store.consistency.status == "ambiguous"
    assert result.route == "human_review"
    assert result.fraud_risk == "unknown"
    assert result.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW


def test_blind_referee_runs_without_raw_files() -> None:
    store = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-BLIND-001",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-form-incident-date",
                    "source_type": "form",
                    "claim": "Collision le 2026-11-17.",
                    "confidence": 1.0,
                    "attributes": {"incident_type": "collision"},
                },
                {
                    "evidence_id": "ev-pdf-estimate-amount",
                    "source_type": "pdf",
                    "claim": "Devis 2000 EUR.",
                    "confidence": 0.99,
                    "attributes": {"amount_eur": 2000.0},
                },
                {
                    "evidence_id": "ev-contract-policy-status",
                    "source_type": "contract",
                    "claim": "Police active.",
                    "confidence": 0.98,
                    "attributes": {
                        "has_collision_coverage": True,
                        "within_effective_dates": True,
                        "deductible_eur": 400.0,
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
    result = arbitrate_blind(store)
    assert result.coverage_decision == "covered"
    assert result.eligible_payout_eur == 1600.0
    validate_decision_citations(result.decision, store)


def test_intake_rejects_missing_and_unsupported_attachments(tmp_path: Path) -> None:
    bad_ext = tmp_path / "video.mp4"
    bad_ext.write_text("dummy", encoding="utf-8")

    with pytest.raises(IntakeError) as exc_missing:
        normalize_claim_dict(
            {
                "claim_id": "CLM-ERR-1",
                "incident": {"date": "2026-11-17", "description": "Test", "estimated_amount_eur": 100},
                "policy": {"policy_id": "P1", "coverage": ["collision_damage"], "deductible_eur": 0},
                "attachments": ["missing.svg"],
            },
            tmp_path,
        )
    assert exc_missing.value.error.code == ErrorCode.INVALID_INPUT

    with pytest.raises(IntakeError) as exc_ext:
        normalize_claim_dict(
            {
                "claim_id": "CLM-ERR-2",
                "incident": {"date": "2026-11-17", "description": "Test", "estimated_amount_eur": 100},
                "policy": {"policy_id": "P1", "coverage": ["collision_damage"], "deductible_eur": 0},
                "attachments": ["video.mp4"],
            },
            tmp_path,
        )
    assert exc_ext.value.error.code == ErrorCode.INVALID_INPUT


def test_image_low_quality_and_document_extraction_failed(tmp_path: Path) -> None:
    empty_svg = tmp_path / "empty.svg"
    empty_svg.write_text("", encoding="utf-8")
    with pytest.raises(ImageQualityError) as exc_img:
        analyze_image(empty_svg)
    assert exc_img.value.error.code == ErrorCode.LOW_QUALITY

    bad_doc = tmp_path / "broken-estimate.txt"
    bad_doc.write_text("Texte sans montant ni date", encoding="utf-8")
    with pytest.raises(DocumentExtractionError) as exc_doc:
        analyze_document(bad_doc)
    assert exc_doc.value.error.code == ErrorCode.EXTRACTION_FAILED

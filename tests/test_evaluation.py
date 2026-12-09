"""Tests for audit fixes, evaluation metrics, perturbed cases, and standard JSON export."""

from pathlib import Path

from vericlaim.evaluation import run_evaluation_suite, write_example_decision
from vericlaim.intake import load_synthetic_dataset
from vericlaim.config import SYNTHETIC_DATASET_DIR
from vericlaim.orchestrator import run_evidence_pipeline
from vericlaim.referee import arbitrate_blind, to_standard_decision_dict
from vericlaim.schemas import ErrorCode, EvidenceStore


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
    assert report["total_cases"] == 8
    assert report["decision_accuracy"] == 1.0
    assert report["route_accuracy"] == 1.0
    assert report["valid_citation_rate"] == 1.0
    assert report["agent_failure_count"] == 0
    assert report["fraud_metrics"]["confusion_matrix"] == {"tp": 2, "fp": 0, "tn": 6, "fn": 0}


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

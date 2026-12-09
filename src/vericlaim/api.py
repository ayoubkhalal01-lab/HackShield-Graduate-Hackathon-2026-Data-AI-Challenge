"""FastAPI demonstration and evaluation API for VeriClaim."""

from typing import Any

from fastapi import FastAPI, HTTPException

from vericlaim.config import SAMPLE_CLAIM_DIR, SYNTHETIC_DATASET_DIR
from vericlaim.evaluation import run_evaluation_suite
from vericlaim.intake import load_sample_claim, load_synthetic_dataset, normalize_claim_dict
from vericlaim.orchestrator import run_evidence_pipeline
from vericlaim.referee import arbitrate_blind, to_standard_decision_dict
from vericlaim.validation import VeriClaimValidationError

app = FastAPI(title="VeriClaim API", version="0.4.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok", "mode": "deterministic-local"}


@app.get("/claims/demo")
def evaluate_demo_claim() -> dict[str, Any]:
    """Run the full pipeline on the official sample-claim demo."""
    dossier = load_sample_claim(SAMPLE_CLAIM_DIR)
    store = run_evidence_pipeline(dossier)
    result = arbitrate_blind(store)
    return {
        "evidence_store": store.model_dump(),
        "decision": to_standard_decision_dict(result, store),
        "letter": result.letter,
    }


@app.get("/claims/{claim_id}/evaluate")
def evaluate_known_claim(claim_id: str) -> dict[str, Any]:
    """Evaluate CLM-DEMO-001 or any claim from synthetic-dataset."""
    dossiers = {d.claim_id: d for d in [load_sample_claim(SAMPLE_CLAIM_DIR)] + load_synthetic_dataset(SYNTHETIC_DATASET_DIR)}
    if claim_id not in dossiers:
        raise HTTPException(status_code=404, detail=f"Unknown claim_id '{claim_id}'.")
    store = run_evidence_pipeline(dossiers[claim_id])
    result = arbitrate_blind(store)
    return {
        "evidence_store": store.model_dump(),
        "decision": to_standard_decision_dict(result, store),
        "letter": result.letter,
    }


@app.post("/claims/evaluate")
def evaluate_custom_claim(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and evaluate a custom claim JSON payload resolved relative to sample-claim."""
    try:
        dossier = normalize_claim_dict(payload, SAMPLE_CLAIM_DIR)
        store = run_evidence_pipeline(dossier)
        result = arbitrate_blind(store)
    except VeriClaimValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.error.model_dump()) from exc

    return {
        "evidence_store": store.model_dump(),
        "decision": to_standard_decision_dict(result, store),
        "letter": result.letter,
    }


@app.get("/evaluation/report")
def evaluation_report() -> dict[str, Any]:
    """Run and return the evaluation metrics across synthetic and perturbed cases."""
    return run_evaluation_suite(include_perturbed=True)

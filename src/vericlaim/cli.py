"""Command-line entry point to run VeriClaim on sample-claim and synthetic-dataset."""

import json

from vericlaim.config import SAMPLE_CLAIM_DIR, SYNTHETIC_DATASET_DIR
from vericlaim.intake import load_sample_claim, load_synthetic_dataset
from vericlaim.orchestrator import run_evidence_pipeline
from vericlaim.referee import arbitrate_blind


def main() -> None:
    dossiers = [load_sample_claim(SAMPLE_CLAIM_DIR)] + load_synthetic_dataset(SYNTHETIC_DATASET_DIR)
    summary = []
    for dossier in dossiers:
        store = run_evidence_pipeline(dossier)
        result = arbitrate_blind(store)
        summary.append(
            {
                "claim_id": result.claim_id,
                "coverage_decision": result.coverage_decision,
                "route": result.route,
                "fraud_risk": result.fraud_risk,
                "fraud_score": store.fraud.score,
                "consistency_status": store.consistency.status,
                "required_citations": list(result.required_citations),
                "eligible_payout_eur": result.eligible_payout_eur,
            }
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

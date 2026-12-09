"""FastAPI endpoint tests for VeriClaim."""

from fastapi.testclient import TestClient

from vericlaim.api import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_demo_claim_endpoint() -> None:
    resp = client.get("/claims/demo")
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"]["claim_id"] == "CLM-DEMO-001"
    assert body["decision"]["decision"] == "covered"
    assert body["decision"]["eligible_amount_eur"] == 1550.0


def test_known_claim_and_not_found() -> None:
    resp = client.get("/claims/CLM-SYN-003/evaluate")
    assert resp.status_code == 200
    assert resp.json()["decision"]["route"] == "fraud_review"

    missing = client.get("/claims/CLM-DOES-NOT-EXIST/evaluate")
    assert missing.status_code == 404


def test_custom_claim_evaluate_and_validation_error() -> None:
    ok_resp = client.post(
        "/claims/evaluate",
        json={
            "claim_id": "CLM-API-001",
            "incident": {
                "date": "2026-11-17",
                "type": "collision",
                "description": "Choc lateral.",
                "estimated_amount_eur": 1850,
            },
            "policy": {
                "policy_id": "POL-API-001",
                "coverage": ["collision_damage"],
                "deductible_eur": 300,
            },
            "attachments": ["damage-left-side.svg", "repair-estimate.txt"],
        },
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["decision"]["eligible_amount_eur"] == 1550.0

    err_resp = client.post(
        "/claims/evaluate",
        json={
            "claim_id": "CLM-API-ERR",
            "incident": {"date": "2026-11-17", "description": "Test", "estimated_amount_eur": 100},
            "policy": {"policy_id": "P1", "coverage": ["collision_damage"], "deductible_eur": 0},
            "attachments": ["missing-file.svg"],
        },
    )
    assert err_resp.status_code == 422
    assert err_resp.json()["detail"]["code"] == "invalid_input"


def test_evaluation_report_endpoint() -> None:
    resp = client.get("/evaluation/report")
    assert resp.status_code == 200
    report = resp.json()
    assert report["total_cases"] == 8
    assert report["valid_citation_rate"] == 1.0

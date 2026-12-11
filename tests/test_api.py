"""FastAPI endpoint tests for VeriClaim."""

import base64
import io
import json
from pathlib import Path
import tempfile

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pymupdf

from vericlaim.api import _EVALUATED_CLAIMS, _SESSION_SUBMISSIONS, app
from vericlaim.audit import clear_audit_registry

client = TestClient(app)


def _make_png_base64() -> str:
    img = Image.new("RGB", (160, 120), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    for x in range(10, 150, 16):
        draw.rectangle([x, 15, x + 8, 105], fill=(30, 60, 120), outline=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_pdf_base64(text: str) -> str:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return base64.b64encode(pdf_bytes).decode("ascii")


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
    assert report["total_cases"] == 14
    assert report["valid_citation_rate"] == 1.0


def test_list_claims_and_x_trace_id_headers_no_regression() -> None:
    clear_audit_registry()
    _EVALUATED_CLAIMS.clear()
    _SESSION_SUBMISSIONS.clear()

    list_resp = client.get("/claims")
    assert list_resp.status_code == 200
    claims = list_resp.json()["claims"]
    claim_ids = [row["claim_id"] for row in claims]
    assert claim_ids[:5] == ["CLM-DEMO-001", "CLM-SYN-001", "CLM-SYN-002", "CLM-SYN-003", "CLM-SYN-004"]
    assert all(row["status"] == "pending" and row["decision"] is None for row in claims[:5])

    demo_resp = client.get("/claims/demo")
    assert demo_resp.status_code == 200
    assert set(demo_resp.json().keys()) == {"evidence_store", "decision", "letter"}
    demo_trace = demo_resp.headers.get("X-Trace-Id")
    assert demo_trace is not None and demo_trace.startswith("trc-")

    syn_resp = client.get("/claims/CLM-SYN-003/evaluate")
    assert syn_resp.status_code == 200
    assert set(syn_resp.json().keys()) == {"evidence_store", "decision", "letter"}
    syn_trace = syn_resp.headers.get("X-Trace-Id")
    assert syn_trace is not None and syn_trace.startswith("trc-")
    assert client.get(f"/audit/{syn_trace}").status_code == 200

    list_after = {row["claim_id"]: row for row in client.get("/claims").json()["claims"]}
    assert list_after["CLM-DEMO-001"]["status"] == "evaluated"
    assert list_after["CLM-DEMO-001"]["decision"] == "covered"
    assert list_after["CLM-DEMO-001"]["trace_id"] == demo_trace
    assert list_after["CLM-SYN-003"]["route"] == "fraud_review"


def test_submit_claim_with_pdf_image_and_multiple_attachments_and_cleanup() -> None:
    clear_audit_registry()
    _EVALUATED_CLAIMS.clear()
    _SESSION_SUBMISSIONS.clear()

    pdf_b64 = _make_pdf_base64(
        "Reference: DEV-SUB-01\nDate du devis: 2026-11-18\nZone: avant\nMontant total TTC: 1400 EUR\n"
    )
    png_b64 = _make_png_base64()

    before_dirs = {p.name for p in Path(tempfile.gettempdir()).glob("vericlaim_submit_*")}
    resp = client.post(
        "/claims/submit",
        json={
            "claim_id": "CLM-SUB-001",
            "incident": {
                "date": "2026-11-17",
                "type": "collision",
                "description": "Choc avant en stationnement.",
                "estimated_amount_eur": 1400,
            },
            "policy": {
                "policy_id": "POL-SUB-001",
                "effective_from": "2026-01-01",
                "effective_to": "2026-12-31",
                "coverage": ["collision_damage"],
                "deductible_eur": 300,
            },
            "attachments": [
                {"filename": "devis-garage.pdf", "content_base64": pdf_b64},
                {"filename": "photo-avant.png", "content_base64": png_b64},
            ],
        },
    )
    after_dirs = {p.name for p in Path(tempfile.gettempdir()).glob("vericlaim_submit_*")}
    assert after_dirs == before_dirs  # temp directory cleaned up

    assert resp.status_code == 200
    body = resp.json()
    assert body["claim_id"] == "CLM-SUB-001"
    assert body["decision"]["decision"] == "covered"
    assert body["decision"]["eligible_amount_eur"] == 1100.0
    assert body["trace_id"] == resp.headers.get("X-Trace-Id")

    serialized_body = json.dumps(body)
    assert "vericlaim_submit_" not in serialized_body

    audit_resp = client.get(f"/audit/{body['trace_id']}")
    assert audit_resp.status_code == 200
    journey = audit_resp.json()
    assert journey["claim_id"] == "CLM-SUB-001"
    assert "DEC_COVERED" in journey["rules_applied"]
    assert "vericlaim_submit_" not in json.dumps(journey)

    claims_by_id = {row["claim_id"]: row for row in client.get("/claims").json()["claims"]}
    assert "CLM-SUB-001" in claims_by_id
    assert claims_by_id["CLM-SUB-001"]["source"] == "session-submit"
    assert claims_by_id["CLM-SUB-001"]["decision"] == "covered"


def test_submit_claim_validation_errors_and_cleanup() -> None:
    base_incident = {
        "date": "2026-11-17",
        "type": "collision",
        "description": "Collision",
        "estimated_amount_eur": 1000,
    }
    base_policy = {
        "policy_id": "POL-ERR",
        "effective_from": "2026-01-01",
        "effective_to": "2026-12-31",
        "coverage": ["collision_damage"],
        "deductible_eur": 200,
    }

    # 1. Invalid Base64
    r_b64 = client.post(
        "/claims/submit",
        json={
            "claim_id": "CLM-ERR-B64",
            "incident": base_incident,
            "policy": base_policy,
            "attachments": [{"filename": "devis.txt", "content_base64": "!!!not-base64!!!"}],
        },
    )
    assert r_b64.status_code == 422

    # 2. Forbidden extension
    r_ext = client.post(
        "/claims/submit",
        json={
            "claim_id": "CLM-ERR-EXT",
            "incident": base_incident,
            "policy": base_policy,
            "attachments": [
                {"filename": "malware.exe", "content_base64": base64.b64encode(b"MZ").decode("ascii")}
            ],
        },
    )
    assert r_ext.status_code == 422

    # 3. Path traversal
    r_trav = client.post(
        "/claims/submit",
        json={
            "claim_id": "CLM-ERR-TRAV",
            "incident": base_incident,
            "policy": base_policy,
            "attachments": [
                {"filename": "../secret.txt", "content_base64": base64.b64encode(b"hello").decode("ascii")}
            ],
        },
    )
    assert r_trav.status_code == 422

    # 4. Oversized file (> 10 MB)
    oversized_b64 = base64.b64encode(b"A" * (10 * 1024 * 1024 + 10)).decode("ascii")
    r_big = client.post(
        "/claims/submit",
        json={
            "claim_id": "CLM-ERR-BIG",
            "incident": base_incident,
            "policy": base_policy,
            "attachments": [{"filename": "huge.txt", "content_base64": oversized_b64}],
        },
    )
    assert r_big.status_code == 413

    # 5. Missing required fields
    r_missing = client.post(
        "/claims/submit",
        json={
            "claim_id": "CLM-ERR-MISS",
            "attachments": [
                {"filename": "devis.txt", "content_base64": base64.b64encode(b"Date du devis: 2026-11-18\nMontant total TTC: 500 EUR").decode("ascii")}
            ],
        },
    )
    assert r_missing.status_code == 422

    # 6. Controlled pipeline failure (unparseable text estimate) + temp dir cleanup
    before_dirs = {p.name for p in Path(tempfile.gettempdir()).glob("vericlaim_submit_*")}
    r_pipe = client.post(
        "/claims/submit",
        json={
            "claim_id": "CLM-ERR-PIPE",
            "incident": base_incident,
            "policy": base_policy,
            "attachments": [
                {"filename": "bad-devis.txt", "content_base64": base64.b64encode(b"Aucun montant ni date").decode("ascii")}
            ],
        },
    )
    after_dirs = {p.name for p in Path(tempfile.gettempdir()).glob("vericlaim_submit_*")}
    assert r_pipe.status_code == 422
    assert r_pipe.json()["detail"]["code"] == "extraction_failed"
    assert after_dirs == before_dirs


def test_dashboard_serving_and_end_to_end_flows() -> None:
    clear_audit_registry()
    _EVALUATED_CLAIMS.clear()
    _SESSION_SUBMISSIONS.clear()

    # 1. Dashboard HTML and static assets
    for route_path in ("/", "/dashboard"):
        page = client.get(route_path)
        assert page.status_code == 200
        assert "text/html" in page.headers.get("content-type", "")
        assert "VeriClaim" in page.text
        assert "Déposer un sinistre" in page.text
        assert "Audit Trail chronologique" in page.text

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert "--primary" in css_resp.text

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "/claims/submit" in js_resp.text
    assert "/audit/" in js_resp.text

    # 2. Submit a fraud-triggering PDF + image (pre-incident estimate + >30% amount gap)
    fraud_pdf_b64 = _make_pdf_base64(
        "Reference: DEV-FRD-99\nDate du devis: 2026-11-10\nZone: avant\nMontant total TTC: 4500 EUR\n"
    )
    png_b64 = _make_png_base64()
    sub_resp = client.post(
        "/claims/submit",
        json={
            "claim_id": "CLM-E2E-FRD",
            "incident": {
                "date": "2026-11-17",
                "type": "collision",
                "description": "Choc avant.",
                "estimated_amount_eur": 1500,
            },
            "policy": {
                "policy_id": "POL-E2E",
                "effective_from": "2026-01-01",
                "effective_to": "2026-12-31",
                "coverage": ["collision_damage"],
                "deductible_eur": 300,
            },
            "attachments": [
                {"filename": "devis-suspect.pdf", "content_base64": fraud_pdf_b64},
                {"filename": "photo.png", "content_base64": png_b64},
            ],
        },
    )
    assert sub_resp.status_code == 200
    sub_body = sub_resp.json()
    assert sub_body["decision"]["decision"] == "undetermined"
    assert sub_body["decision"]["route"] == "fraud_review"
    assert sub_body["decision"]["eligible_amount_eur"] is None
    assert sub_body["decision"]["needs_human_review"] is True
    assert sub_body["trace_id"] == sub_resp.headers.get("X-Trace-Id")

    # 3. Verify GET /claims and GET /claims/{id}/evaluate return consistent session data
    claims_map = {row["claim_id"]: row for row in client.get("/claims").json()["claims"]}
    assert claims_map["CLM-E2E-FRD"]["route"] == "fraud_review"
    assert claims_map["CLM-E2E-FRD"]["trace_id"] == sub_body["trace_id"]

    eval_cached = client.get("/claims/CLM-E2E-FRD/evaluate")
    assert eval_cached.status_code == 200
    assert eval_cached.headers.get("X-Trace-Id") == sub_body["trace_id"]
    assert eval_cached.json()["decision"]["route"] == "fraud_review"

    # 4. Verify Audit Trail consistency
    audit_resp = client.get(f"/audit/{sub_body['trace_id']}")
    assert audit_resp.status_code == 200
    journey = audit_resp.json()
    assert journey["final_status"] == "fraud_review"
    assert "DEC_FRAUD_REVIEW" in journey["rules_applied"]

    # 5. Empty attachments rejected cleanly
    empty_att = client.post(
        "/claims/submit",
        json={
            "claim_id": "CLM-EMPTY-ATT",
            "incident": {
                "date": "2026-11-17",
                "type": "collision",
                "description": "Test",
                "estimated_amount_eur": 1000,
            },
            "policy": {
                "policy_id": "POL-E2E",
                "effective_from": "2026-01-01",
                "effective_to": "2026-12-31",
                "coverage": ["collision_damage"],
                "deductible_eur": 200,
            },
            "attachments": [],
        },
    )
    assert empty_att.status_code == 422

"""Unit tests for the timestamped, privacy-safe Audit Trail models (STEP 7.1)."""

from datetime import datetime
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from pydantic import ValidationError

from vericlaim.agents.document_agent import DocumentExtractionError
from vericlaim.agents.image_agent import ImageQualityError
from vericlaim.api import app
from vericlaim.audit import (
    AuditEvent,
    AuditTrail,
    clear_audit_registry,
    get_audit_trail,
    get_latest_audit_trail_for_claim,
    register_audit_trail,
    safe_record_audit_event,
)
from vericlaim.config import SAMPLE_CLAIM_DIR, SYNTHETIC_DATASET_DIR
from vericlaim.evaluation import build_perturbed_cases
from vericlaim.intake import load_sample_claim, load_synthetic_dataset, normalize_claim_dict
from vericlaim.orchestrator import run_evidence_pipeline
from vericlaim.referee import arbitrate_blind


def test_audit_event_creation_utc_and_dedup_evidence_ids() -> None:
    ev = AuditEvent(
        trace_id="trc-001",
        claim_id="CLM-SYN-001",
        stage="referee",
        status="completed",
        rule_id="DEC_COVERED_AUTOMATIC",
        evidence_ids=["ev-form-1", "ev-pdf-1", "ev-form-1"],
        details={"route": "automatic", "payout_eur": 1550.0},
    )
    assert ev.trace_id == "trc-001"
    assert ev.claim_id == "CLM-SYN-001"
    assert ev.timestamp_utc.endswith("Z")
    assert ev.evidence_ids == ["ev-form-1", "ev-pdf-1"]
    assert ev.details == {"route": "automatic", "payout_eur": 1550.0}


def test_audit_event_optional_rule_id_and_empty_evidence_ids() -> None:
    ev = AuditEvent(
        trace_id="trc-002",
        claim_id="CLM-SYN-002",
        stage="intake",
        status="started",
    )
    assert ev.rule_id is None
    assert ev.evidence_ids == []
    assert ev.details == {}


def test_audit_event_validates_required_fields_and_utc_timestamp() -> None:
    with pytest.raises(ValidationError):
        AuditEvent(trace_id="  ", claim_id="CLM-1", stage="intake", status="started")

    with pytest.raises(ValidationError):
        AuditEvent(trace_id="trc-1", claim_id="", stage="intake", status="started")

    with pytest.raises(ValidationError):
        AuditEvent(
            trace_id="trc-1",
            claim_id="CLM-1",
            timestamp_utc="2026-12-10T12:00:00",  # missing UTC offset
            stage="intake",
            status="started",
        )

    with pytest.raises(ValidationError):
        AuditEvent(
            trace_id="trc-1",
            claim_id="CLM-1",
            timestamp_utc="2026-12-10T12:00:00+02:00",  # non-UTC offset
            stage="intake",
            status="started",
        )

    with pytest.raises(ValidationError):
        AuditEvent(
            trace_id="trc-1",
            claim_id="CLM-1",
            stage="unknown_stage",  # type: ignore[arg-type]
            status="started",
        )


def test_audit_event_filters_absolute_paths_and_sensitive_data() -> None:
    ev = AuditEvent(
        trace_id="trc-sec",
        claim_id="CLM-SEC-1",
        stage="image_agent",
        status="completed",
        details={
            "source_ref": "damage-left-side.svg",
            "win_path": "D:\\AXAHACKTHON\\data\\sample-claim\\photo.png",
            "unix_path": "/home/user/claims/photo.png",
            "path_obj": Path("C:/secret/doc.pdf"),
            "gps_lat": 48.8566,
            "longitude": 2.3522,
            "incident_description": "Free-text personal description",
            "raw_bytes": b"\x89PNG",
            "nested": {"email": "a@b.com", "ok": 42, "abs": "C:\\Users\\Ayoub\\file.txt"},
        },
    )
    assert "gps_lat" not in ev.details
    assert "longitude" not in ev.details
    assert "incident_description" not in ev.details
    assert "raw_bytes" not in ev.details
    assert ev.details["source_ref"] == "damage-left-side.svg"
    assert ev.details["win_path"] == "[REDACTED_PATH]"
    assert ev.details["unix_path"] == "[REDACTED_PATH]"
    assert ev.details["path_obj"] == "[REDACTED_PATH]"
    assert ev.details["nested"] == {"ok": 42, "abs": "[REDACTED_PATH]"}

    serialized = ev.to_json()
    assert "AXAHACKTHON" not in serialized
    assert "/home/user" not in serialized
    assert "48.8566" not in serialized
    assert "a@b.com" not in serialized


def test_audit_trail_correlation_chronological_order_and_serialization() -> None:
    trail = AuditTrail(claim_id="CLM-SYN-003", trace_id="trc-syn-003")

    # Add out of chronological order intentionally to verify chronological sorting
    trail.add_event(
        stage="referee",
        status="fraud_review",
        rule_id="DEC_FRAUD_REVIEW",
        evidence_ids=["ev-form-1", "ev-pdf-1"],
        timestamp_utc="2026-12-10T10:00:03Z",
        details={"fraud_score": 0.8},
    )
    trail.add_event(
        stage="intake",
        status="completed",
        timestamp_utc="2026-12-10T10:00:01Z",
    )
    trail.add_event(
        stage="analysis",
        status="warning",
        rule_id="FRD_ESTIMATE_BEFORE_INCIDENT",
        evidence_ids=["ev-pdf-1"],
        timestamp_utc="2026-12-10T10:00:02Z",
    )

    ordered = trail.get_events()
    assert [e.stage for e in ordered] == ["intake", "analysis", "referee"]

    journey = trail.reconstruct_journey()
    assert journey["trace_id"] == "trc-syn-003"
    assert journey["claim_id"] == "CLM-SYN-003"
    assert journey["event_count"] == 3
    assert journey["stages"] == ["intake", "analysis", "referee"]
    assert journey["final_status"] == "fraud_review"
    assert journey["rules_applied"] == ["FRD_ESTIMATE_BEFORE_INCIDENT", "DEC_FRAUD_REVIEW"]
    assert journey["evidence_ids"] == ["ev-pdf-1", "ev-form-1"]

    parsed_json = json.loads(trail.to_json())
    assert parsed_json == journey

    jsonl_lines = trail.to_jsonl().splitlines()
    assert len(jsonl_lines) == 3
    assert [json.loads(line)["stage"] for line in jsonl_lines] == ["intake", "analysis", "referee"]


def test_audit_trail_rejects_mismatched_trace_or_claim_id() -> None:
    trail = AuditTrail(claim_id="CLM-A", trace_id="trc-A")

    wrong_trace = AuditEvent(
        trace_id="trc-B",
        claim_id="CLM-A",
        stage="intake",
        status="started",
    )
    with pytest.raises(ValueError, match="trace_id"):
        trail.add_event(wrong_trace)

    wrong_claim = AuditEvent(
        trace_id="trc-A",
        claim_id="CLM-B",
        stage="intake",
        status="started",
    )
    with pytest.raises(ValueError, match="claim_id"):
        trail.add_event(wrong_claim)


def test_pipeline_audit_trail_full_journey_and_four_routes() -> None:
    clear_audit_registry()
    dossiers = {d.claim_id: d for d in load_synthetic_dataset(SYNTHETIC_DATASET_DIR)}

    expected_by_claim = {
        "CLM-SYN-001": ("covered", "automatic", "DEC_COVERED", True, True),
        "CLM-SYN-002": ("undetermined", "human_review", "DEC_HUMAN_REVIEW", True, False),
        "CLM-SYN-003": ("undetermined", "fraud_review", "DEC_FRAUD_REVIEW", True, True),
        "CLM-SYN-004": ("not_covered", "automatic", "DEC_EXCLUSION_C02", False, True),
    }

    seen_traces: set[str] = set()
    for claim_id, (exp_dec, exp_route, exp_rule, has_img, has_pdf) in expected_by_claim.items():
        dossier = dossiers[claim_id]
        store = run_evidence_pipeline(dossier)
        result = arbitrate_blind(store)

        assert result.coverage_decision == exp_dec
        assert result.route == exp_route
        assert result.decision_rule_id == exp_rule
        assert result.trace_id is not None
        assert result.trace_id not in seen_traces
        seen_traces.add(result.trace_id)

        trail = get_audit_trail(result.trace_id)
        assert trail is not None
        assert trail.claim_id == claim_id

        events = trail.get_events()
        assert all(ev.trace_id == result.trace_id and ev.claim_id == claim_id for ev in events)
        stages = [ev.stage for ev in events]
        assert stages[0] == "intake"
        assert "form_extraction" in stages
        assert ("image_analysis" in stages) is has_img
        assert ("document_extraction" in stages) is has_pdf
        assert "consistency_analysis" in stages
        assert "fraud_analysis" in stages
        assert "contract_analysis" in stages
        assert "evidence_collection" in stages
        assert "arbitration" in stages
        assert "citation_validation" in stages
        assert stages[-1] == "pipeline_completion"

        journey = trail.reconstruct_journey()
        assert exp_rule in journey["rules_applied"]
        known_ids = {ev.evidence_id for ev in store.evidences}
        assert all(ev_id in known_ids for ev_id in journey["evidence_ids"])

        serialized = trail.to_json()
        assert str(SAMPLE_CLAIM_DIR) not in serialized
        assert str(SYNTHETIC_DATASET_DIR) not in serialized


def test_pipeline_audit_trail_records_controlled_errors_without_sensitive_leaks(tmp_path: Path) -> None:
    clear_audit_registry()

    empty_svg = tmp_path / "empty.svg"
    empty_svg.write_text("", encoding="utf-8")
    dossier_img_err = normalize_claim_dict(
        {
            "claim_id": "CLM-ERR-IMG",
            "incident": {
                "date": "2026-11-17",
                "description": "Private personal incident description",
                "estimated_amount_eur": 500,
            },
            "policy": {"policy_id": "POL-1", "coverage": ["collision_damage"], "deductible_eur": 100},
            "attachments": ["empty.svg"],
        },
        tmp_path,
    )
    with pytest.raises(ImageQualityError):
        run_evidence_pipeline(dossier_img_err)

    trail_img = get_latest_audit_trail_for_claim("CLM-ERR-IMG")
    assert trail_img is not None
    events_img = trail_img.get_events()
    assert events_img[-1].stage == "image_analysis"
    assert events_img[-1].status == "failed"
    assert events_img[-1].details["error_code"] == "low_quality"
    assert str(tmp_path) not in trail_img.to_json()
    assert "Private personal incident description" not in trail_img.to_json()

    bad_doc = tmp_path / "broken.txt"
    bad_doc.write_text("Unparseable content", encoding="utf-8")
    dossier_doc_err = normalize_claim_dict(
        {
            "claim_id": "CLM-ERR-DOC",
            "incident": {"date": "2026-11-17", "description": "Collision", "estimated_amount_eur": 500},
            "policy": {"policy_id": "POL-1", "coverage": ["collision_damage"], "deductible_eur": 100},
            "attachments": ["broken.txt"],
        },
        tmp_path,
    )
    with pytest.raises(DocumentExtractionError):
        run_evidence_pipeline(dossier_doc_err)

    trail_doc = get_latest_audit_trail_for_claim("CLM-ERR-DOC")
    assert trail_doc is not None
    assert trail_doc.get_events()[-1].stage == "document_extraction"
    assert trail_doc.get_events()[-1].status == "failed"
    assert trail_doc.get_events()[-1].details["error_code"] == "extraction_failed"


def test_api_audit_endpoint_and_no_regression_on_existing_responses() -> None:
    clear_audit_registry()
    client = TestClient(app)

    resp = client.get("/claims/demo")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"evidence_store", "decision", "letter"}
    assert body["decision"]["claim_id"] == "CLM-DEMO-001"
    assert body["decision"]["decision"] == "covered"

    trail = get_latest_audit_trail_for_claim("CLM-DEMO-001")
    assert trail is not None
    audit_resp = client.get(f"/audit/{trail.trace_id}")
    assert audit_resp.status_code == 200
    journey = audit_resp.json()
    assert journey["claim_id"] == "CLM-DEMO-001"
    assert journey["final_status"] == "completed"
    assert "DEC_COVERED" in journey["rules_applied"]

    missing_audit = client.get("/audit/trc-does-not-exist")
    assert missing_audit.status_code == 404


def test_audit_failure_never_breaks_pipeline_or_masks_business_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken_add_event(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("Simulated audit failure")

    monkeypatch.setattr(AuditTrail, "add_event", broken_add_event)

    dossier = load_sample_claim(SAMPLE_CLAIM_DIR)
    store = run_evidence_pipeline(dossier)
    result = arbitrate_blind(store)
    assert result.coverage_decision == "covered"
    assert result.route == "automatic"
    assert result.eligible_payout_eur == 1550.0

    # Also verify business errors are not masked when audit fails
    empty_svg = tmp_path / "empty.svg"
    empty_svg.write_text("", encoding="utf-8")
    bad_dossier = normalize_claim_dict(
        {
            "claim_id": "CLM-ERR-MASK",
            "incident": {"date": "2026-11-17", "description": "Collision", "estimated_amount_eur": 500},
            "policy": {"policy_id": "POL-1", "coverage": ["collision_damage"], "deductible_eur": 100},
            "attachments": ["empty.svg"],
        },
        tmp_path,
    )
    with pytest.raises(ImageQualityError):
        run_evidence_pipeline(bad_dossier)


def test_chronological_integrity_durations_no_duplicates_and_reconstruction() -> None:
    clear_audit_registry()
    dossier = load_sample_claim(SAMPLE_CLAIM_DIR)
    store = run_evidence_pipeline(dossier)
    result = arbitrate_blind(store)
    assert result.trace_id is not None

    trail = get_audit_trail(result.trace_id)
    assert trail is not None
    events = trail.get_events()

    parsed_times = [datetime.fromisoformat(ev.timestamp_utc.replace("Z", "+00:00")) for ev in events]
    for prev_t, next_t in zip(parsed_times, parsed_times[1:]):
        assert prev_t <= next_t

    for ev in events:
        assert ev.timestamp_utc.endswith("Z")
        assert ev.trace_id == result.trace_id
        assert ev.claim_id == dossier.claim_id
        if ev.duration_ms is not None:
            assert ev.duration_ms >= 0.0

    stages = [ev.stage for ev in events]
    for singleton_stage in ("intake", "arbitration", "citation_validation", "pipeline_completion"):
        assert stages.count(singleton_stage) == 1

    journey = trail.reconstruct_journey()
    assert journey["events"] == [ev.model_dump() for ev in events]
    assert journey["stages"] == stages


def test_decision_consistency_across_four_routes_and_isolated_suspicion() -> None:
    clear_audit_registry()
    dossiers = {d.claim_id: d for d in load_synthetic_dataset(SYNTHETIC_DATASET_DIR)}
    perturbed = {c.dossier.claim_id: c.dossier for c in build_perturbed_cases()}

    cases_and_expected = [
        (dossiers["CLM-SYN-001"], "covered", "automatic", "DEC_COVERED", "completed"),
        (dossiers["CLM-SYN-004"], "not_covered", "automatic", "DEC_EXCLUSION_C02", "completed"),
        (dossiers["CLM-SYN-002"], "undetermined", "human_review", "DEC_HUMAN_REVIEW", "human_review"),
        (dossiers["CLM-SYN-003"], "undetermined", "fraud_review", "DEC_FRAUD_REVIEW", "fraud_review"),
        (perturbed["CLM-PERT-007"], "undetermined", "human_review", "DEC_HUMAN_REVIEW", "human_review"),
    ]

    for dossier, exp_dec, exp_route, exp_rule, exp_status in cases_and_expected:
        store = run_evidence_pipeline(dossier)
        result = arbitrate_blind(store)

        assert result.coverage_decision == exp_dec
        assert result.route == exp_route
        assert result.decision_rule_id == exp_rule
        assert result.trace_id is not None

        trail = get_audit_trail(result.trace_id)
        assert trail is not None
        by_stage = {ev.stage: ev for ev in trail.get_events()}

        arb_ev = by_stage["arbitration"]
        cit_ev = by_stage["citation_validation"]
        comp_ev = by_stage["pipeline_completion"]

        assert arb_ev.rule_id == exp_rule
        assert arb_ev.status == exp_status
        assert arb_ev.details["decision"] == exp_dec
        assert arb_ev.details["route"] == exp_route
        assert cit_ev.details["valid"] is True
        assert comp_ev.rule_id == exp_rule
        assert comp_ev.status == exp_status

        cited_in_decision = sorted({ev_id for c in result.decision.citations for ev_id in c.evidence_ids})
        assert sorted(arb_ev.evidence_ids) == cited_in_decision

    # Isolated suspicion (CLM-PERT-007) must never be classified as confirmed fraud
    susp_trail = get_latest_audit_trail_for_claim("CLM-PERT-007")
    assert susp_trail is not None
    assert susp_trail.reconstruct_journey()["final_status"] == "human_review"
    assert "DEC_FRAUD_REVIEW" not in susp_trail.reconstruct_journey()["rules_applied"]


def test_security_privacy_no_leaks_in_json_jsonl_or_api() -> None:
    clear_audit_registry()
    trail = AuditTrail(claim_id="CLM-PRIV-001", trace_id="trc-priv-001")
    trail.add_event(
        stage="image_analysis",
        status="completed",
        evidence_ids=["ev-image-1"],
        details={
            "source_ref": "photo.jpg",
            "win_path": "C:\\Users\\Ayoub\\Secret\\photo.jpg",
            "unix_path": "/var/log/claims/photo.jpg",
            "unc_path": "\\\\fileserver\\claims\\photo.jpg",
            "path_obj": Path("D:/private/doc.pdf"),
            "gps_coordinates": "48.8566,2.3522",
            "email": "client@example.com",
            "phone": "+33601020304",
            "personal_data": {"iban": "FR761234567890", "address": "10 rue de Paris"},
            "incident_description": "Sensitive free-text description",
            "raw_bytes": b"\x89PNG\r\n",
            "api_token": "tok_live_secret_123",
            "password": "super-secret-password",
            "client_secret": "sec_xyz",
            "nested_list": [
                {"token": "hidden", "safe_metric": 12},
                "C:\\Secret\\nested.txt",
                "/tmp/secret.txt",
            ],
        },
    )
    register_audit_trail(trail)

    json_out = trail.to_json()
    jsonl_out = trail.to_jsonl()
    client = TestClient(app)
    api_resp = client.get("/audit/trc-priv-001")
    assert api_resp.status_code == 200
    api_out = json.dumps(api_resp.json())

    forbidden_substrings = [
        "Users\\Ayoub",
        "/var/log/claims",
        "fileserver",
        "D:/private",
        "48.8566",
        "client@example.com",
        "+33601020304",
        "FR761234567890",
        "10 rue de Paris",
        "Sensitive free-text description",
        "tok_live_secret_123",
        "super-secret-password",
        "sec_xyz",
        "C:\\Secret",
        "/tmp/secret.txt",
    ]
    for payload in (json_out, jsonl_out, api_out):
        for secret in forbidden_substrings:
            assert secret not in payload
        assert "photo.jpg" in payload
        assert "safe_metric" in payload


def test_audit_robustness_registry_limits_multiple_traces_and_invalid_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Empty registry & empty trail
    clear_audit_registry()
    assert get_audit_trail("trc-missing") is None
    assert get_latest_audit_trail_for_claim("CLM-MISSING") is None
    empty_trail = AuditTrail(claim_id="CLM-EMPTY")
    empty_journey = empty_trail.reconstruct_journey()
    assert empty_journey["event_count"] == 0
    assert empty_journey["final_status"] is None

    # 2. Unknown trace_id via API -> 404
    client = TestClient(app)
    assert client.get("/audit/trc-unknown-999").status_code == 404

    # 3. Multiple traces for the same claim_id
    dossier = load_sample_claim(SAMPLE_CLAIM_DIR)
    store_1 = run_evidence_pipeline(dossier)
    res_1 = arbitrate_blind(store_1)
    store_2 = run_evidence_pipeline(dossier)
    res_2 = arbitrate_blind(store_2)
    assert res_1.trace_id is not None and res_2.trace_id is not None
    assert res_1.trace_id != res_2.trace_id
    assert get_audit_trail(res_1.trace_id) is not None
    assert get_audit_trail(res_2.trace_id) is not None
    latest = get_latest_audit_trail_for_claim(dossier.claim_id)
    assert latest is not None and latest.trace_id == res_2.trace_id

    # 4. Registry bounded at 500 trails
    clear_audit_registry()
    created_ids: list[str] = []
    for idx in range(505):
        t = AuditTrail(claim_id=f"CLM-BOUND-{idx}", trace_id=f"trc-bound-{idx}")
        register_audit_trail(t)
        created_ids.append(t.trace_id)
    assert get_audit_trail(created_ids[0]) is None
    assert get_audit_trail(created_ids[-1]) is not None

    # 5. Invalid events rejected
    with pytest.raises(ValidationError):
        AuditEvent(
            trace_id="trc-bad",
            claim_id="CLM-BAD",
            stage="intake",
            status="completed",
            duration_ms=-1.0,
        )
    with pytest.raises(ValidationError):
        AuditEvent(
            trace_id="trc-bad",
            claim_id="CLM-BAD",
            stage="intake",
            status="completed",
            duration_ms=float("nan"),
        )
    with pytest.raises(ValidationError):
        AuditEvent(
            trace_id="trc-bad",
            claim_id="CLM-BAD",
            stage="intake",
            status="completed",
            evidence_ids=[""],
        )

    # 6. Serialization failure handled safely by safe_record_audit_event without crashing
    def broken_add_event(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise TypeError("Serialization error")

    monkeypatch.setattr(AuditTrail, "add_event", broken_add_event)
    assert safe_record_audit_event(empty_trail, stage="intake", status="completed") is None



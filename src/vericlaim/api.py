"""FastAPI demonstration and evaluation API for VeriClaim."""

import base64
import binascii
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from vericlaim.audit import AuditTrail, get_audit_trail, register_audit_trail, safe_record_audit_event
from vericlaim.config import SAMPLE_CLAIM_DIR, SYNTHETIC_DATASET_DIR
from vericlaim.evaluation import run_evaluation_suite
from vericlaim.intake import load_sample_claim, load_synthetic_dataset, normalize_claim_dict
from vericlaim.orchestrator import run_evidence_pipeline
from vericlaim.referee import RefereeResult, arbitrate_blind, to_standard_decision_dict
from vericlaim.schemas import ErrorCode, EvidenceStore
from vericlaim.validation import VeriClaimValidationError

ALLOWED_UPLOAD_EXTENSIONS = frozenset({".pdf", ".png", ".jpg", ".jpeg", ".webp", ".svg", ".txt", ".md"})
MAX_UPLOAD_FILE_BYTES = 10 * 1024 * 1024  # 10 MB per file
MAX_UPLOAD_TOTAL_BYTES = 25 * 1024 * 1024  # 25 MB per claim
MAX_UPLOAD_FILES = 10
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MAX_SESSION_CLAIMS = 500

_EVALUATED_CLAIMS: dict[str, dict[str, Any]] = {}
_SESSION_SUBMISSIONS: dict[str, dict[str, Any]] = {}

app = FastAPI(title="VeriClaim API", version="0.4.0")

_STATIC_DIR = Path(__file__).resolve().parent / "static"
if _STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
@app.get("/dashboard", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    """Serve the VeriClaim Dashboard HTML page."""
    return FileResponse(_STATIC_DIR / "index.html")

_cors_origins = [
    origin.strip()
    for origin in os.environ.get("VERICLAIM_CORS_ORIGINS", "").split(",")
    if origin.strip() and origin.strip() != "*"
]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Trace-Id"],
    )


def _record_claim_evaluation(
    *,
    claim_id: str,
    source: str,
    store: EvidenceStore,
    result: RefereeResult,
    decision_dict: dict[str, Any],
    store_full_payload: bool = False,
) -> None:
    """Store evaluated claim summary (and optional session payload) in bounded memory."""
    if len(_EVALUATED_CLAIMS) >= _MAX_SESSION_CLAIMS and claim_id not in _EVALUATED_CLAIMS:
        oldest = next(iter(_EVALUATED_CLAIMS))
        _EVALUATED_CLAIMS.pop(oldest, None)
    _EVALUATED_CLAIMS[claim_id] = {
        "claim_id": claim_id,
        "source": source,
        "status": "evaluated",
        "decision": result.coverage_decision,
        "route": result.route,
        "fraud_score": store.fraud.score,
        "eligible_amount_eur": result.eligible_payout_eur,
        "trace_id": result.trace_id,
    }
    if store_full_payload:
        if len(_SESSION_SUBMISSIONS) >= _MAX_SESSION_CLAIMS and claim_id not in _SESSION_SUBMISSIONS:
            oldest_sub = next(iter(_SESSION_SUBMISSIONS))
            _SESSION_SUBMISSIONS.pop(oldest_sub, None)
        _SESSION_SUBMISSIONS[claim_id] = {
            "evidence_store": store.model_dump(),
            "decision": decision_dict,
            "letter": result.letter,
            "trace_id": result.trace_id,
        }


def _validate_and_decode_attachment(raw_item: Any, seen_names: set[str]) -> tuple[str, bytes]:
    """Validate filename, extension, size, and Base64 payload for a submitted attachment."""
    if not isinstance(raw_item, dict):
        raise HTTPException(
            status_code=422,
            detail={"code": ErrorCode.INVALID_INPUT.value, "message": "Each attachment must be an object.", "details": {}},
        )
    raw_name = raw_item.get("filename")
    raw_b64 = raw_item.get("content_base64")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise HTTPException(
            status_code=422,
            detail={"code": ErrorCode.INVALID_INPUT.value, "message": "Attachment 'filename' is required.", "details": {}},
        )
    if "/" in raw_name or "\\" in raw_name or ".." in raw_name or "\x00" in raw_name:
        raise HTTPException(
            status_code=422,
            detail={"code": ErrorCode.INVALID_INPUT.value, "message": "Invalid attachment filename (path traversal rejected).", "details": {}},
        )
    safe_name = Path(raw_name.strip()).name
    if not safe_name or safe_name in {".", ".."} or not _SAFE_FILENAME_RE.fullmatch(safe_name):
        raise HTTPException(
            status_code=422,
            detail={"code": ErrorCode.INVALID_INPUT.value, "message": "Attachment filename contains unsupported characters.", "details": {}},
        )
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail={
                "code": ErrorCode.INVALID_INPUT.value,
                "message": f"Unsupported file extension '{ext}'.",
                "details": {"allowed_extensions": sorted(ALLOWED_UPLOAD_EXTENSIONS)},
            },
        )
    if safe_name in seen_names:
        raise HTTPException(
            status_code=422,
            detail={"code": ErrorCode.INVALID_INPUT.value, "message": f"Duplicate attachment filename '{safe_name}'.", "details": {}},
        )
    seen_names.add(safe_name)

    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise HTTPException(
            status_code=422,
            detail={"code": ErrorCode.INVALID_INPUT.value, "message": f"Missing Base64 content for '{safe_name}'.", "details": {}},
        )
    b64_payload = raw_b64.strip()
    if b64_payload.startswith("data:") and ";base64," in b64_payload:
        b64_payload = b64_payload.split(";base64,", 1)[1].strip()

    if len(b64_payload) > ((MAX_UPLOAD_FILE_BYTES * 4) // 3) + 16:
        raise HTTPException(
            status_code=413,
            detail={"code": ErrorCode.INVALID_INPUT.value, "message": f"File '{safe_name}' exceeds 10 MB limit.", "details": {}},
        )
    try:
        decoded = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": ErrorCode.INVALID_INPUT.value, "message": f"Invalid Base64 content for '{safe_name}'.", "details": {}},
        ) from exc

    if not decoded:
        raise HTTPException(
            status_code=422,
            detail={"code": ErrorCode.INVALID_INPUT.value, "message": f"Empty file content for '{safe_name}'.", "details": {}},
        )
    if len(decoded) > MAX_UPLOAD_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail={"code": ErrorCode.INVALID_INPUT.value, "message": f"File '{safe_name}' exceeds 10 MB limit.", "details": {}},
        )
    return safe_name, decoded


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok", "mode": "deterministic-local"}


@app.get("/claims")
def list_claims() -> dict[str, list[dict[str, Any]]]:
    """List demo, synthetic, and session-submitted claims without re-running evaluations."""
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    demo_id = "CLM-DEMO-001"
    seen_ids.add(demo_id)
    rows.append(
        _EVALUATED_CLAIMS.get(
            demo_id,
            {
                "claim_id": demo_id,
                "source": "sample-claim",
                "status": "pending",
                "decision": None,
                "route": None,
                "fraud_score": None,
                "eligible_amount_eur": None,
                "trace_id": None,
            },
        )
    )

    for dossier in load_synthetic_dataset(SYNTHETIC_DATASET_DIR):
        cid = dossier.claim_id
        seen_ids.add(cid)
        rows.append(
            _EVALUATED_CLAIMS.get(
                cid,
                {
                    "claim_id": cid,
                    "source": "synthetic-dataset",
                    "status": "pending",
                    "decision": None,
                    "route": None,
                    "fraud_score": None,
                    "eligible_amount_eur": None,
                    "trace_id": None,
                },
            )
        )

    for cid, summary in _EVALUATED_CLAIMS.items():
        if cid not in seen_ids:
            rows.append(summary)

    return {"claims": rows}


@app.get("/claims/demo")
def evaluate_demo_claim(response: Response) -> dict[str, Any]:
    """Run the full pipeline on the official sample-claim demo."""
    dossier = load_sample_claim(SAMPLE_CLAIM_DIR)
    store = run_evidence_pipeline(dossier)
    result = arbitrate_blind(store)
    decision_dict = to_standard_decision_dict(result, store)
    _record_claim_evaluation(
        claim_id=dossier.claim_id,
        source="sample-claim",
        store=store,
        result=result,
        decision_dict=decision_dict,
    )
    if result.trace_id:
        response.headers["X-Trace-Id"] = result.trace_id
    return {
        "evidence_store": store.model_dump(),
        "decision": decision_dict,
        "letter": result.letter,
    }


@app.get("/claims/{claim_id}/evaluate")
def evaluate_known_claim(claim_id: str, response: Response) -> dict[str, Any]:
    """Evaluate CLM-DEMO-001, a synthetic-dataset claim, or return a session-submitted claim."""
    if claim_id in _SESSION_SUBMISSIONS:
        cached = _SESSION_SUBMISSIONS[claim_id]
        if cached.get("trace_id"):
            response.headers["X-Trace-Id"] = str(cached["trace_id"])
        return {
            "evidence_store": cached["evidence_store"],
            "decision": cached["decision"],
            "letter": cached["letter"],
        }

    dossiers = {d.claim_id: d for d in [load_sample_claim(SAMPLE_CLAIM_DIR)] + load_synthetic_dataset(SYNTHETIC_DATASET_DIR)}
    if claim_id not in dossiers:
        raise HTTPException(status_code=404, detail=f"Unknown claim_id '{claim_id}'.")
    store = run_evidence_pipeline(dossiers[claim_id])
    result = arbitrate_blind(store)
    decision_dict = to_standard_decision_dict(result, store)
    source = "sample-claim" if claim_id == "CLM-DEMO-001" else "synthetic-dataset"
    _record_claim_evaluation(
        claim_id=claim_id,
        source=source,
        store=store,
        result=result,
        decision_dict=decision_dict,
    )
    if result.trace_id:
        response.headers["X-Trace-Id"] = result.trace_id
    return {
        "evidence_store": store.model_dump(),
        "decision": decision_dict,
        "letter": result.letter,
    }


@app.post("/claims/evaluate")
def evaluate_custom_claim(payload: dict[str, Any], response: Response) -> dict[str, Any]:
    """Validate and evaluate a custom claim JSON payload resolved relative to sample-claim."""
    raw_claim_id = str(payload.get("claim_id", "")).strip() if isinstance(payload, dict) else ""
    trail_claim_id = raw_claim_id or "CLM-UNKNOWN"
    try:
        trail: AuditTrail | None = AuditTrail(claim_id=trail_claim_id)
        register_audit_trail(trail)
    except Exception:
        trail = None

    try:
        dossier = normalize_claim_dict(payload, SAMPLE_CLAIM_DIR)
        store = run_evidence_pipeline(dossier, audit_trail=trail)
        result = arbitrate_blind(store, audit_trail=trail)
    except VeriClaimValidationError as exc:
        safe_record_audit_event(
            trail,
            stage="intake",
            status="failed",
            details={"error_code": exc.error.code.value},
        )
        raise HTTPException(status_code=422, detail=exc.error.model_dump()) from exc

    decision_dict = to_standard_decision_dict(result, store)
    _record_claim_evaluation(
        claim_id=dossier.claim_id,
        source="custom-evaluate",
        store=store,
        result=result,
        decision_dict=decision_dict,
    )
    if result.trace_id:
        response.headers["X-Trace-Id"] = result.trace_id
    return {
        "evidence_store": store.model_dump(),
        "decision": decision_dict,
        "letter": result.letter,
    }


@app.post("/claims/submit")
def submit_claim_with_uploads(payload: dict[str, Any], response: Response) -> dict[str, Any]:
    """Submit a new claim with Base64-encoded attachments processed in an isolated temp directory."""
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=422,
            detail={"code": ErrorCode.INVALID_INPUT.value, "message": "Payload must be a JSON object.", "details": {}},
        )
    raw_attachments = payload.get("attachments")
    if not isinstance(raw_attachments, list) or not raw_attachments:
        raise HTTPException(
            status_code=422,
            detail={"code": ErrorCode.INVALID_INPUT.value, "message": "At least one attachment is required.", "details": {}},
        )
    if len(raw_attachments) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=422,
            detail={"code": ErrorCode.INVALID_INPUT.value, "message": f"At most {MAX_UPLOAD_FILES} attachments are allowed.", "details": {}},
        )

    seen_names: set[str] = set()
    decoded_files: list[tuple[str, bytes]] = []
    total_bytes = 0
    for item in raw_attachments:
        safe_name, decoded = _validate_and_decode_attachment(item, seen_names)
        total_bytes += len(decoded)
        if total_bytes > MAX_UPLOAD_TOTAL_BYTES:
            raise HTTPException(
                status_code=413,
                detail={"code": ErrorCode.INVALID_INPUT.value, "message": "Total attachment size exceeds 25 MB limit.", "details": {}},
            )
        decoded_files.append((safe_name, decoded))

    raw_claim_id = str(payload.get("claim_id", "")).strip()
    trail_claim_id = raw_claim_id or "CLM-UNKNOWN"
    try:
        trail: AuditTrail | None = AuditTrail(claim_id=trail_claim_id)
        register_audit_trail(trail)
    except Exception:
        trail = None

    temp_dir = Path(tempfile.mkdtemp(prefix="vericlaim_submit_"))
    try:
        attachment_names: list[str] = []
        for safe_name, decoded in decoded_files:
            (temp_dir / safe_name).write_bytes(decoded)
            attachment_names.append(safe_name)

        normalized_input = dict(payload)
        normalized_input["attachments"] = attachment_names

        dossier = normalize_claim_dict(normalized_input, temp_dir)
        store = run_evidence_pipeline(dossier, audit_trail=trail)
        result = arbitrate_blind(store, audit_trail=trail)
    except VeriClaimValidationError as exc:
        safe_record_audit_event(
            trail,
            stage="intake",
            status="failed",
            details={"error_code": exc.error.code.value},
        )
        raise HTTPException(status_code=422, detail=exc.error.model_dump()) from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    decision_dict = to_standard_decision_dict(result, store)
    _record_claim_evaluation(
        claim_id=dossier.claim_id,
        source="session-submit",
        store=store,
        result=result,
        decision_dict=decision_dict,
        store_full_payload=True,
    )
    if result.trace_id:
        response.headers["X-Trace-Id"] = result.trace_id

    return {
        "claim_id": dossier.claim_id,
        "evidence_store": store.model_dump(),
        "decision": decision_dict,
        "letter": result.letter,
        "trace_id": result.trace_id,
    }


@app.get("/audit/{trace_id}")
def get_audit_journey(trace_id: str) -> dict[str, Any]:
    """Retrieve the reconstructed in-memory audit journey for a given trace_id."""
    trail = get_audit_trail(trace_id)
    if trail is None:
        raise HTTPException(status_code=404, detail=f"Unknown trace_id '{trace_id}'.")
    return trail.reconstruct_journey()


@app.get("/evaluation/report")
def evaluation_report() -> dict[str, Any]:
    """Run and return the evaluation metrics across synthetic and perturbed cases."""
    return run_evaluation_suite(include_perturbed=True)

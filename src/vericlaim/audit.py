"""Timestamped, correlated, and privacy-safe audit trail models for VeriClaim."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path, PurePath
import re
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

AuditStage = Literal[
    "intake",
    "form_extraction",
    "document_extraction",
    "image_analysis",
    "contract_analysis",
    "evidence_collection",
    "consistency_analysis",
    "fraud_analysis",
    "citation_validation",
    "arbitration",
    "pipeline_completion",
    "form_agent",
    "image_agent",
    "document_agent",
    "analysis",
    "contract_agent",
    "validation",
    "referee",
    "export",
]

AuditStatus = Literal[
    "started",
    "completed",
    "warning",
    "failed",
    "human_review",
    "fraud_review",
]

_FORBIDDEN_DETAIL_KEYS = frozenset(
    {
        "gps",
        "latitude",
        "longitude",
        "lat",
        "lon",
        "exif_gps",
        "raw_bytes",
        "raw_content",
        "file_bytes",
        "image_bytes",
        "document_bytes",
        "incident_description",
        "description",
        "personal_data",
        "pii",
        "email",
        "phone",
        "address",
        "ssn",
        "iban",
        "password",
        "secret",
        "token",
    }
)

_ABS_PATH_PATTERNS = (
    re.compile(r"^[A-Za-z]:[\\/]"),
    re.compile(r"^\\\\"),
    re.compile(r"^/(?:Users|home|var|tmp|etc|opt|mnt|root|srv|app|workspaces?)/", re.IGNORECASE),
)

_MAX_DETAIL_STR_LEN = 512


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format ending with 'Z'."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def generate_trace_id() -> str:
    """Generate a unique non-empty trace identifier."""
    return f"trc-{uuid4().hex[:16]}"


def _parse_utc_iso(value: str) -> datetime:
    """Parse an ISO-8601 timestamp string and ensure it carries UTC offset."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("timestamp_utc must be a non-empty ISO-8601 string")
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError("timestamp_utc must explicitly be in UTC (Z or +00:00)")
    return parsed


def _is_forbidden_key(key: str) -> bool:
    lowered = key.strip().lower()
    if lowered in _FORBIDDEN_DETAIL_KEYS:
        return True
    return any(
        token in lowered
        for token in ("gps", "password", "secret", "token", "raw_bytes", "file_bytes", "description", "pii")
    )


def _is_absolute_path_str(value: str) -> bool:
    stripped = value.strip()
    return any(pattern.search(stripped) for pattern in _ABS_PATH_PATTERNS)


def _sanitize_value(value: Any) -> Any:
    """Sanitize a single audit detail value to avoid leaking paths, binary data, or non-finite floats."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float values are not allowed in audit details")
        return value
    if isinstance(value, (Path, PurePath)):
        return "[REDACTED_PATH]"
    if isinstance(value, bytes):
        return "[REDACTED_BINARY]"
    if isinstance(value, str):
        if _is_absolute_path_str(value):
            return "[REDACTED_PATH]"
        return value[:_MAX_DETAIL_STR_LEN]
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, dict):
        return sanitize_audit_details(value)
    return str(value)[:_MAX_DETAIL_STR_LEN]


def sanitize_audit_details(details: dict[str, Any]) -> dict[str, Any]:
    """Filter out sensitive keys, binary payloads, and absolute filesystem paths."""
    if not isinstance(details, dict):
        raise ValueError("details must be a dictionary")
    sanitized: dict[str, Any] = {}
    for raw_key, raw_val in details.items():
        key = str(raw_key).strip()
        if not key or _is_forbidden_key(key):
            continue
        sanitized[key] = _sanitize_value(raw_val)
    return sanitized


class AuditEvent(BaseModel):
    """Single timestamped, privacy-safe audit event for a claim processing step."""

    trace_id: str = Field(min_length=1)
    claim_id: str = Field(min_length=1)
    timestamp_utc: str = Field(default_factory=utc_now_iso)
    stage: AuditStage
    status: AuditStatus
    rule_id: Optional[str] = None
    evidence_ids: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    duration_ms: Optional[float] = Field(default=None, ge=0.0)

    @field_validator("duration_ms", mode="before")
    @classmethod
    def _validate_duration_ms(cls, value: Any) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("duration_ms must be a finite non-negative number")
        parsed = float(value)
        if not math.isfinite(parsed) or parsed < 0.0:
            raise ValueError("duration_ms must be a finite non-negative number")
        return round(parsed, 3)

    @field_validator("trace_id", "claim_id", mode="before")
    @classmethod
    def _validate_non_empty_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Identifier must be a non-empty string")
        return value.strip()

    @field_validator("timestamp_utc", mode="before")
    @classmethod
    def _validate_timestamp_utc(cls, value: Any) -> str:
        parsed = _parse_utc_iso(value)
        return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

    @field_validator("rule_id", mode="before")
    @classmethod
    def _validate_rule_id(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("rule_id must be None or a non-empty string")
        return value.strip()

    @field_validator("evidence_ids", mode="before")
    @classmethod
    def _validate_unique_evidence_ids(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, (list, tuple)):
            raise ValueError("evidence_ids must be a list or tuple of strings")
        deduped: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Each evidence_id must be a non-empty string")
            cleaned = item.strip()
            if cleaned not in deduped:
                deduped.append(cleaned)
        return deduped

    @field_validator("details", mode="before")
    @classmethod
    def _validate_details(cls, value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        return sanitize_audit_details(value)

    def to_json(self) -> str:
        """Return a stable JSON representation of this audit event."""
        return json.dumps(self.model_dump(), sort_keys=True, ensure_ascii=False)


class AuditTrail:
    """In-memory chronological audit trail correlating events for one claim trace."""

    def __init__(self, claim_id: str, trace_id: Optional[str] = None) -> None:
        if not isinstance(claim_id, str) or not claim_id.strip():
            raise ValueError("claim_id must be a non-empty string")
        resolved_trace = generate_trace_id() if trace_id is None else trace_id
        if not isinstance(resolved_trace, str) or not resolved_trace.strip():
            raise ValueError("trace_id must be a non-empty string")
        self.claim_id: str = claim_id.strip()
        self.trace_id: str = resolved_trace.strip()
        self._events: list[AuditEvent] = []

    def add_event(
        self,
        event: Optional[AuditEvent] = None,
        *,
        stage: Optional[AuditStage] = None,
        status: Optional[AuditStatus] = None,
        rule_id: Optional[str] = None,
        evidence_ids: Optional[list[str]] = None,
        details: Optional[dict[str, Any]] = None,
        timestamp_utc: Optional[str] = None,
        duration_ms: Optional[float] = None,
    ) -> AuditEvent:
        """Append an AuditEvent after verifying trace_id and claim_id correlation."""
        if event is None:
            if stage is None or status is None:
                raise ValueError("stage and status are required when event is not provided")
            event = AuditEvent(
                trace_id=self.trace_id,
                claim_id=self.claim_id,
                timestamp_utc=timestamp_utc or utc_now_iso(),
                stage=stage,
                status=status,
                rule_id=rule_id,
                evidence_ids=evidence_ids or [],
                details=details or {},
                duration_ms=duration_ms,
            )
        else:
            if event.trace_id != self.trace_id:
                raise ValueError(
                    f"Event trace_id '{event.trace_id}' does not match trail '{self.trace_id}'"
                )
            if event.claim_id != self.claim_id:
                raise ValueError(
                    f"Event claim_id '{event.claim_id}' does not match trail '{self.claim_id}'"
                )
        self._events.append(event)
        return event

    def get_events(self) -> list[AuditEvent]:
        """Return all events sorted chronologically by timestamp_utc (stable on ties)."""
        return [
            ev
            for _, ev in sorted(
                enumerate(self._events),
                key=lambda pair: (_parse_utc_iso(pair[1].timestamp_utc), pair[0]),
            )
        ]

    def reconstruct_journey(self) -> dict[str, Any]:
        """Reconstruct the chronological processing journey of the claim."""
        ordered = self.get_events()
        rules_applied: list[str] = []
        evidence_ids: list[str] = []
        stages: list[str] = []
        for ev in ordered:
            stages.append(ev.stage)
            if ev.rule_id and ev.rule_id not in rules_applied:
                rules_applied.append(ev.rule_id)
            for ev_id in ev.evidence_ids:
                if ev_id not in evidence_ids:
                    evidence_ids.append(ev_id)

        return {
            "trace_id": self.trace_id,
            "claim_id": self.claim_id,
            "event_count": len(ordered),
            "stages": stages,
            "final_status": ordered[-1].status if ordered else None,
            "rules_applied": rules_applied,
            "evidence_ids": evidence_ids,
            "events": [ev.model_dump() for ev in ordered],
        }

    def to_json(self) -> str:
        """Serialize the reconstructed chronological journey to stable JSON."""
        return json.dumps(self.reconstruct_journey(), sort_keys=True, ensure_ascii=False)

    def to_jsonl(self) -> str:
        """Serialize chronological events as newline-delimited JSON (JSONL)."""
        return "\n".join(ev.to_json() for ev in self.get_events())


_MAX_REGISTRY_TRAILS = 500
_TRAIL_BY_TRACE_ID: dict[str, AuditTrail] = {}
_ACTIVE_TRACE_BY_CLAIM_ID: dict[str, str] = {}


def safe_record_audit_event(
    trail: Optional[AuditTrail],
    *,
    stage: AuditStage,
    status: AuditStatus,
    rule_id: Optional[str] = None,
    evidence_ids: Optional[list[str]] = None,
    details: Optional[dict[str, Any]] = None,
    duration_ms: Optional[float] = None,
) -> Optional[AuditEvent]:
    """Record an audit event without ever propagating audit errors to the caller."""
    if trail is None:
        return None
    try:
        return trail.add_event(
            stage=stage,
            status=status,
            rule_id=rule_id,
            evidence_ids=evidence_ids,
            details=details,
            duration_ms=duration_ms,
        )
    except Exception:
        return None


def register_audit_trail(trail: AuditTrail) -> None:
    """Register an AuditTrail in the bounded in-memory lookup registry (no disk persistence)."""
    try:
        if len(_TRAIL_BY_TRACE_ID) >= _MAX_REGISTRY_TRAILS and trail.trace_id not in _TRAIL_BY_TRACE_ID:
            oldest_key = next(iter(_TRAIL_BY_TRACE_ID))
            _TRAIL_BY_TRACE_ID.pop(oldest_key, None)
        _TRAIL_BY_TRACE_ID[trail.trace_id] = trail
        _ACTIVE_TRACE_BY_CLAIM_ID[trail.claim_id] = trail.trace_id
    except Exception:
        return


def get_audit_trail(trace_id: str) -> Optional[AuditTrail]:
    """Retrieve a registered AuditTrail by trace_id from memory."""
    return _TRAIL_BY_TRACE_ID.get(trace_id)


def get_latest_audit_trail_for_claim(claim_id: str) -> Optional[AuditTrail]:
    """Retrieve the most recent active AuditTrail for a claim_id, if present."""
    trace_id = _ACTIVE_TRACE_BY_CLAIM_ID.get(claim_id)
    if trace_id is None:
        return None
    return _TRAIL_BY_TRACE_ID.get(trace_id)


def clear_audit_registry() -> None:
    """Clear the in-memory audit trail registry (primarily for isolated tests)."""
    _TRAIL_BY_TRACE_ID.clear()
    _ACTIVE_TRACE_BY_CLAIM_ID.clear()

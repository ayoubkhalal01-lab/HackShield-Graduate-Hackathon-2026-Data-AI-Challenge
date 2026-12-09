"""Pydantic v2 models aligned with contracts/evidence-store.schema.json."""

from enum import StrEnum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class ErrorCode(StrEnum):
    """Minimal observable error states defined in ARCHITECTURE.md."""

    INVALID_INPUT = "invalid_input"
    LOW_QUALITY = "low_quality"
    EXTRACTION_FAILED = "extraction_failed"
    CITATION_INVALID = "citation_invalid"
    NEEDS_HUMAN_REVIEW = "needs_human_review"


class ErrorDetail(BaseModel):
    """Structured error payload for pipeline failures."""

    code: ErrorCode
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class EvidenceItem(BaseModel):
    """Single structured evidence item produced by a specialist agent."""

    evidence_id: str = Field(pattern=r"^ev-[a-z0-9-]+$")
    source_type: Literal["form", "image", "pdf", "audio", "contract"]
    source_ref: Optional[str] = None
    claim: str
    confidence: float = Field(ge=0.0, le=1.0)
    attributes: dict[str, Any] = Field(default_factory=dict)

    @field_validator("confidence", mode="before")
    @classmethod
    def _reject_bool_confidence(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("confidence must be a number, not a boolean")
        return value


class FraudAssessment(BaseModel):
    """Explainable fraud score and signals."""

    score: float = Field(ge=0.0, le=1.0)
    signals: list[str]

    @field_validator("score", mode="before")
    @classmethod
    def _reject_bool_score(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("fraud.score must be a number, not a boolean")
        return value


class ConsistencyCheck(BaseModel):
    """Cross-modal consistency assessment."""

    status: Literal["consistent", "ambiguous", "inconsistent"]
    issues: list[str]


class EvidenceStore(BaseModel):
    """Official EvidenceStore contract shared between specialists and the blind referee."""

    claim_id: str
    domain: Literal["auto"]
    evidences: list[EvidenceItem]
    fraud: FraudAssessment
    consistency: ConsistencyCheck


class DecisionCitation(BaseModel):
    """Claim-level statement backed by one or more evidence IDs."""

    statement: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)


class ArbitrationDecision(BaseModel):
    """Output produced by the blind referee reading only the validated EvidenceStore."""

    claim_id: str
    decision: Literal["approve", "reject", "needs_human_review"]
    rationale: str = Field(min_length=1)
    citations: list[DecisionCitation] = Field(default_factory=list)
    error_state: Optional[ErrorCode] = None

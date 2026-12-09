"""Contract and error-state tests for the VeriClaim EvidenceStore."""

import copy
import json
from pathlib import Path

import pytest

from vericlaim import (
    ArbitrationDecision,
    CitationValidationError,
    ContractValidationError,
    DecisionCitation,
    ErrorCode,
    EvidenceStore,
    validate_decision_citations,
    validate_evidence_store,
)
from vericlaim.config import SAMPLE_CLAIM_DIR


@pytest.fixture()
def sample_payload() -> dict:
    path: Path = SAMPLE_CLAIM_DIR / "expected-evidence-store.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def test_expected_evidence_store_is_valid(sample_payload: dict) -> None:
    store = validate_evidence_store(sample_payload)
    assert isinstance(store, EvidenceStore)
    assert store.claim_id == "CLM-DEMO-001"
    assert store.domain == "auto"
    assert len(store.evidences) == 6
    assert store.consistency.status == "consistent"


@pytest.mark.parametrize(
    "missing_key",
    ["claim_id", "domain", "evidences", "fraud", "consistency"],
)
def test_missing_top_level_required_field_raises_invalid_input(
    sample_payload: dict, missing_key: str
) -> None:
    broken = copy.deepcopy(sample_payload)
    del broken[missing_key]
    with pytest.raises(ContractValidationError) as exc_info:
        validate_evidence_store(broken)
    assert exc_info.value.error.code == ErrorCode.INVALID_INPUT


def test_missing_evidence_required_field_raises_invalid_input(sample_payload: dict) -> None:
    broken = copy.deepcopy(sample_payload)
    del broken["evidences"][0]["evidence_id"]
    with pytest.raises(ContractValidationError) as exc_info:
        validate_evidence_store(broken)
    assert exc_info.value.error.code == ErrorCode.INVALID_INPUT


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p.__setitem__("domain", "home"),
        lambda p: p["fraud"].__setitem__("score", 1.5),
        lambda p: p["fraud"].__setitem__("score", True),
        lambda p: p["evidences"][0].__setitem__("confidence", "high"),
        lambda p: p["evidences"][0].__setitem__("confidence", -0.1),
        lambda p: p["evidences"][0].__setitem__("evidence_id", "bad-id"),
        lambda p: p["evidences"][0].__setitem__("source_type", "video"),
        lambda p: p["consistency"].__setitem__("status", "unknown"),
    ],
)
def test_incorrect_types_or_constraints_raise_invalid_input(
    sample_payload: dict, mutator
) -> None:
    broken = copy.deepcopy(sample_payload)
    mutator(broken)
    with pytest.raises(ContractValidationError) as exc_info:
        validate_evidence_store(broken)
    assert exc_info.value.error.code == ErrorCode.INVALID_INPUT


def test_non_dict_payload_raises_invalid_input() -> None:
    with pytest.raises(ContractValidationError) as exc_info:
        validate_evidence_store(["not", "a", "dict"])  # type: ignore[arg-type]
    assert exc_info.value.error.code == ErrorCode.INVALID_INPUT


def test_valid_decision_citations_pass(sample_payload: dict) -> None:
    store = validate_evidence_store(sample_payload)
    decision = ArbitrationDecision(
        claim_id=store.claim_id,
        decision="approve",
        rationale="Dommage coherent et garantie active.",
        citations=[
            DecisionCitation(
                statement="Dommage lateral confirme et couvert.",
                evidence_ids=["ev-image-left-side-damage", "ev-policy-collision-coverage"],
            )
        ],
    )
    validate_decision_citations(decision, store)


def test_unknown_citation_raises_citation_invalid(sample_payload: dict) -> None:
    store = validate_evidence_store(sample_payload)
    decision = ArbitrationDecision(
        claim_id=store.claim_id,
        decision="approve",
        rationale="Decision basee sur une preuve inexistante.",
        citations=[
            DecisionCitation(
                statement="Preuve inventee.",
                evidence_ids=["ev-non-existent-id"],
            )
        ],
    )
    with pytest.raises(CitationValidationError) as exc_info:
        validate_decision_citations(decision, store)
    assert exc_info.value.error.code == ErrorCode.CITATION_INVALID
    assert "ev-non-existent-id" in exc_info.value.error.details["missing_evidence_ids"]


def test_all_minimal_error_states_are_defined() -> None:
    expected = {
        "invalid_input",
        "low_quality",
        "extraction_failed",
        "citation_invalid",
        "needs_human_review",
    }
    assert {code.value for code in ErrorCode} == expected

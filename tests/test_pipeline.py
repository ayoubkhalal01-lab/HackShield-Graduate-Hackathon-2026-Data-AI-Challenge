"""Unit and end-to-end tests for the VeriClaim STEP 3 pipeline."""

import json
from pathlib import Path

from PIL import ExifTags, Image, ImageDraw, ImageFilter
import cv2
import pymupdf
import pytest

from vericlaim.agents import document_agent, image_agent
from vericlaim.agents.contract_agent import (
    ContractExtractionError,
    analyze_contract,
    load_contract_clauses,
)
from vericlaim.agents.document_agent import DocumentExtractionError, analyze_document
from vericlaim.agents.image_agent import ImageQualityError, analyze_image
from vericlaim.analysis import assess_fraud_and_consistency
from vericlaim.config import SAMPLE_CLAIM_DIR, SYNTHETIC_DATASET_DIR
from vericlaim.intake import (
    ClassifiedAttachment,
    IntakeError,
    NormalizedClaimDossier,
    NormalizedPolicy,
    load_sample_claim,
    load_synthetic_dataset,
    normalize_claim_dict,
)
from vericlaim.orchestrator import _deduplicate_evidence_ids, run_evidence_pipeline
from vericlaim.referee import arbitrate_blind, to_standard_decision_dict
from vericlaim.schemas import ErrorCode, EvidenceItem, EvidenceStore
from vericlaim.validation import ContractValidationError, load_official_schema, validate_decision_citations


def test_sample_claim_demo_end_to_end() -> None:
    dossier = load_sample_claim(SAMPLE_CLAIM_DIR)
    store = run_evidence_pipeline(dossier)
    result = arbitrate_blind(store)

    assert store.claim_id == "CLM-DEMO-001"
    assert store.consistency.status == "consistent"
    assert store.fraud.score < 0.2
    assert result.coverage_decision == "covered"
    assert result.route == "automatic"
    assert result.fraud_risk == "low"
    assert result.eligible_payout_eur == 1550.0
    assert set(result.required_citations) == {"C-01", "C-05"}
    validate_decision_citations(result.decision, store)


def test_synthetic_dataset_matches_expected_results() -> None:
    expected_path = SYNTHETIC_DATASET_DIR / "expected-results.json"
    expected_rows = {row["claim_id"]: row for row in json.loads(expected_path.read_text(encoding="utf-8"))}

    dossiers = load_synthetic_dataset(SYNTHETIC_DATASET_DIR)
    assert len(dossiers) == 4

    for dossier in dossiers:
        store = run_evidence_pipeline(dossier)
        result = arbitrate_blind(store)
        expected = expected_rows[dossier.claim_id]

        assert result.coverage_decision == expected["coverage_decision"]
        assert result.route == expected["route"]
        assert result.fraud_risk == expected["fraud_risk"]
        assert list(result.required_citations) == expected["required_citations"]
        validate_decision_citations(result.decision, store)


def test_missing_evidence_is_not_classified_as_fraud() -> None:
    dossiers = {d.claim_id: d for d in load_synthetic_dataset(SYNTHETIC_DATASET_DIR)}
    store = run_evidence_pipeline(dossiers["CLM-SYN-002"])
    result = arbitrate_blind(store)

    assert store.fraud.score < 0.20
    assert store.consistency.status == "ambiguous"
    assert result.route == "human_review"
    assert result.fraud_risk == "unknown"
    assert result.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW


def test_blind_referee_runs_without_raw_files() -> None:
    store = EvidenceStore.model_validate(
        {
            "claim_id": "CLM-BLIND-001",
            "domain": "auto",
            "evidences": [
                {
                    "evidence_id": "ev-form-incident-date",
                    "source_type": "form",
                    "claim": "Collision le 2026-11-17.",
                    "confidence": 1.0,
                    "attributes": {"incident_type": "collision"},
                },
                {
                    "evidence_id": "ev-pdf-estimate-amount",
                    "source_type": "pdf",
                    "claim": "Devis 2000 EUR.",
                    "confidence": 0.99,
                    "attributes": {"amount_eur": 2000.0},
                },
                {
                    "evidence_id": "ev-contract-policy-status",
                    "source_type": "contract",
                    "claim": "Police active.",
                    "confidence": 0.98,
                    "attributes": {
                        "has_collision_coverage": True,
                        "within_effective_dates": True,
                        "deductible_eur": 400.0,
                    },
                },
                {
                    "evidence_id": "ev-contract-c-01",
                    "source_type": "contract",
                    "claim": "Clause C-01",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-01"},
                },
                {
                    "evidence_id": "ev-contract-c-05",
                    "source_type": "contract",
                    "claim": "Clause C-05",
                    "confidence": 0.97,
                    "attributes": {"clause_id": "C-05"},
                },
            ],
            "fraud": {"score": 0.05, "signals": ["RAS"]},
            "consistency": {"status": "consistent", "issues": []},
        }
    )
    result = arbitrate_blind(store)
    assert result.coverage_decision == "covered"
    assert result.eligible_payout_eur == 1600.0
    validate_decision_citations(result.decision, store)


def test_intake_rejects_missing_and_unsupported_attachments(tmp_path: Path) -> None:
    bad_ext = tmp_path / "video.mp4"
    bad_ext.write_text("dummy", encoding="utf-8")

    with pytest.raises(IntakeError) as exc_missing:
        normalize_claim_dict(
            {
                "claim_id": "CLM-ERR-1",
                "incident": {"date": "2026-11-17", "description": "Test", "estimated_amount_eur": 100},
                "policy": {"policy_id": "P1", "coverage": ["collision_damage"], "deductible_eur": 0},
                "attachments": ["missing.svg"],
            },
            tmp_path,
        )
    assert exc_missing.value.error.code == ErrorCode.INVALID_INPUT

    with pytest.raises(IntakeError) as exc_ext:
        normalize_claim_dict(
            {
                "claim_id": "CLM-ERR-2",
                "incident": {"date": "2026-11-17", "description": "Test", "estimated_amount_eur": 100},
                "policy": {"policy_id": "P1", "coverage": ["collision_damage"], "deductible_eur": 0},
                "attachments": ["video.mp4"],
            },
            tmp_path,
        )
    assert exc_ext.value.error.code == ErrorCode.INVALID_INPUT


def test_image_low_quality_and_document_extraction_failed(tmp_path: Path) -> None:
    empty_svg = tmp_path / "empty.svg"
    empty_svg.write_text("", encoding="utf-8")
    with pytest.raises(ImageQualityError) as exc_img:
        analyze_image(empty_svg)
    assert exc_img.value.error.code == ErrorCode.LOW_QUALITY

    bad_doc = tmp_path / "broken-estimate.txt"
    bad_doc.write_text("Texte sans montant ni date", encoding="utf-8")
    with pytest.raises(DocumentExtractionError) as exc_doc:
        analyze_document(bad_doc)
    assert exc_doc.value.error.code == ErrorCode.EXTRACTION_FAILED


def test_multiple_documents_and_images_produce_unique_evidence_ids(tmp_path: Path) -> None:
    sub_a = tmp_path / "a"
    sub_b = tmp_path / "b"
    sub_a.mkdir()
    sub_b.mkdir()

    doc_content = (
        "Reference: DEV-001\n"
        "Date du devis: 2026-11-18\n"
        "Zone: pare-choc arriere\n"
        "Montant total TTC: 1500 EUR\n"
    )
    (sub_a / "devis.txt").write_text(doc_content, encoding="utf-8")
    (sub_b / "devis.md").write_text(doc_content.replace("DEV-001", "DEV-002"), encoding="utf-8")
    (tmp_path / "devis-extra.txt").write_text(doc_content.replace("DEV-001", "DEV-003"), encoding="utf-8")

    svg_ok = '<svg xmlns="http://www.w3.org/2000/svg"><text>Zone: arriere</text><rect fill="#dc4b4b"/></svg>'
    (sub_a / "photo.svg").write_text(svg_ok, encoding="utf-8")
    (sub_b / "photo.svg").write_text(
        svg_ok.replace("Zone: arriere", "Zone: pare-choc arriere"),
        encoding="utf-8",
    )

    dossier = normalize_claim_dict(
        {
            "claim_id": "CLM-MULTI-001",
            "incident": {
                "date": "2026-11-17",
                "description": "Collision arriere avec plusieurs justificatifs",
                "estimated_amount_eur": 1500,
            },
            "policy": {
                "policy_id": "POL-MULTI",
                "effective_from": "2026-01-01",
                "effective_to": "2026-12-31",
                "coverage": ["collision_damage"],
                "deductible_eur": 300,
            },
            "attachments": [
                "a/devis.txt",
                "b/devis.md",
                "devis-extra.txt",
                "a/photo.svg",
                "b/photo.svg",
            ],
        },
        tmp_path,
    )

    store = run_evidence_pipeline(dossier)
    evidence_ids = [ev.evidence_id for ev in store.evidences]
    assert len(evidence_ids) == len(set(evidence_ids))
    assert "ev-pdf-devis" in evidence_ids
    assert "ev-pdf-devis-2" in evidence_ids
    assert "ev-pdf-devis-extra" in evidence_ids
    assert "ev-image-photo" in evidence_ids
    assert "ev-image-photo-2" in evidence_ids

    result = arbitrate_blind(store)
    assert result.coverage_decision == "covered"
    validate_decision_citations(result.decision, store)


def test_deduplicate_evidence_ids_handles_prefixed_collisions() -> None:
    items = [
        EvidenceItem(evidence_id="ev-pdf-devis-2", source_type="pdf", claim="A", confidence=0.9),
        EvidenceItem(evidence_id="ev-pdf-devis", source_type="pdf", claim="B", confidence=0.9),
        EvidenceItem(evidence_id="ev-pdf-devis", source_type="pdf", claim="C", confidence=0.9),
    ]
    deduped = _deduplicate_evidence_ids(items)
    ids = [ev.evidence_id for ev in deduped]
    assert len(ids) == len(set(ids)) == 3
    assert ids == ["ev-pdf-devis-2", "ev-pdf-devis", "ev-pdf-devis-3"]


def test_corrupted_files_and_read_errors_raise_controlled_exceptions(tmp_path: Path) -> None:
    bad_utf8_doc = tmp_path / "binary-garbage.txt"
    bad_utf8_doc.write_bytes(b"\xff\xfe\x00\x80invalid-utf8")
    with pytest.raises(DocumentExtractionError) as exc_doc_decode:
        analyze_document(bad_utf8_doc)
    assert exc_doc_decode.value.error.code == ErrorCode.EXTRACTION_FAILED

    with pytest.raises(DocumentExtractionError) as exc_doc_missing:
        analyze_document(tmp_path / "does-not-exist.txt")
    assert exc_doc_missing.value.error.code == ErrorCode.EXTRACTION_FAILED

    corrupted_svg = tmp_path / "corrupted.svg"
    corrupted_svg.write_text("<svg><unclosed>", encoding="utf-8")
    with pytest.raises(ImageQualityError) as exc_svg_xml:
        analyze_image(corrupted_svg)
    assert exc_svg_xml.value.error.code == ErrorCode.LOW_QUALITY

    bad_utf8_svg = tmp_path / "bad-encoding.svg"
    bad_utf8_svg.write_bytes(b"\xff\xfe\x00\x80<svg/>")
    with pytest.raises(ImageQualityError) as exc_svg_decode:
        analyze_image(bad_utf8_svg)
    assert exc_svg_decode.value.error.code == ErrorCode.LOW_QUALITY

    with pytest.raises(ImageQualityError) as exc_svg_missing:
        analyze_image(tmp_path / "missing-image.svg")
    assert exc_svg_missing.value.error.code == ErrorCode.LOW_QUALITY

    bad_claim_dir = tmp_path / "bad_claim"
    bad_claim_dir.mkdir()
    (bad_claim_dir / "claim.json").write_text("{invalid json", encoding="utf-8")
    with pytest.raises(IntakeError) as exc_json:
        load_sample_claim(bad_claim_dir)
    assert exc_json.value.error.code == ErrorCode.INVALID_INPUT

    with pytest.raises(ContractValidationError) as exc_schema:
        load_official_schema(tmp_path / "missing-schema.json")
    assert exc_schema.value.error.code == ErrorCode.INVALID_INPUT

    dossier = load_sample_claim(SAMPLE_CLAIM_DIR)
    with pytest.raises(ContractExtractionError) as exc_contract:
        analyze_contract(
            dossier=dossier,
            has_repair_estimate=True,
            consistency_status="consistent",
            contract_path=tmp_path / "missing-contract.md",
        )
    assert exc_contract.value.error.code == ErrorCode.EXTRACTION_FAILED


def _create_temp_pdf(path: Path, pages: list[str], password: str | None = None) -> None:
    with pymupdf.open() as doc:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        if password is not None:
            doc.save(
                path,
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=password,
                owner_pw=f"{password}-owner",
            )
        else:
            doc.save(path)


def test_native_pdf_single_and_multipage_extraction_and_citations(tmp_path: Path) -> None:
    single_pdf = tmp_path / "devis-natif.pdf"
    _create_temp_pdf(
        single_pdf,
        [
            "Reference: DEV-PDF-101\nDate du devis: 2026-11-18\nZone: aile gauche\nMontant total TTC: 1850 EUR\n"
        ],
    )
    single_items = analyze_document(single_pdf)
    assert len(single_items) == 1
    ev = single_items[0]
    assert ev.evidence_id == "ev-pdf-devis-natif"
    assert ev.source_type == "pdf"
    assert ev.source_ref == "devis-natif.pdf#page=1"
    assert ev.attributes["amount_eur"] == 1850.0
    assert ev.attributes["estimate_date"] == "2026-11-18"
    assert ev.attributes["reference"] == "DEV-PDF-101"
    assert ev.attributes["zone"] == "aile gauche"
    assert ev.attributes["extraction_method"] == "native_pdf"
    assert ev.attributes["page_count"] == 1
    assert ev.attributes["pages_extracted"] == [1]

    multi_pdf = tmp_path / "devis-multipage.pdf"
    _create_temp_pdf(
        multi_pdf,
        [
            "Reference: DEV-PDF-202\nDate du devis: 2026-11-19\n",
            "Zone: pare-choc avant\nMontant total TTC: 2100 EUR\n",
        ],
    )
    multi_items = analyze_document(multi_pdf)
    assert len(multi_items) == 1
    multi_ev = multi_items[0]
    assert multi_ev.evidence_id == "ev-pdf-devis-multipage"
    assert multi_ev.source_ref == "devis-multipage.pdf#pages=1-2"
    assert multi_ev.attributes["amount_eur"] == 2100.0
    assert multi_ev.attributes["estimate_date"] == "2026-11-19"
    assert multi_ev.attributes["page_count"] == 2
    assert multi_ev.attributes["pages_extracted"] == [1, 2]

    svg_ok = '<svg xmlns="http://www.w3.org/2000/svg"><text>Zone: avant</text><rect fill="#dc4b4b"/></svg>'
    (tmp_path / "damage.svg").write_text(svg_ok, encoding="utf-8")

    dossier = normalize_claim_dict(
        {
            "claim_id": "CLM-PDF-001",
            "incident": {
                "date": "2026-11-17",
                "description": "Collision avant avec devis PDF natif",
                "estimated_amount_eur": 2000,
            },
            "policy": {
                "policy_id": "POL-PDF",
                "effective_from": "2026-01-01",
                "effective_to": "2026-12-31",
                "coverage": ["collision_damage"],
                "deductible_eur": 300,
            },
            "attachments": ["devis-multipage.pdf", "damage.svg"],
        },
        tmp_path,
    )
    store = run_evidence_pipeline(dossier)
    evidence_ids = [item.evidence_id for item in store.evidences]
    assert len(evidence_ids) == len(set(evidence_ids))
    assert "ev-pdf-devis-multipage" in evidence_ids

    result = arbitrate_blind(store)
    assert result.coverage_decision == "covered"
    assert result.eligible_payout_eur == 1800.0
    validate_decision_citations(result.decision, store)


def test_native_pdf_error_handling_corrupted_encrypted_and_empty(tmp_path: Path) -> None:
    corrupted_pdf = tmp_path / "corrupted.pdf"
    corrupted_pdf.write_bytes(b"%PDF-1.4\nnot-a-valid-pdf-body\x00\xff")
    with pytest.raises(DocumentExtractionError) as exc_corrupted:
        analyze_document(corrupted_pdf)
    assert exc_corrupted.value.error.code == ErrorCode.EXTRACTION_FAILED

    encrypted_pdf = tmp_path / "protected.pdf"
    _create_temp_pdf(
        encrypted_pdf,
        ["Reference: DEV-SEC\nDate du devis: 2026-11-18\nMontant total TTC: 900 EUR\n"],
        password="secret",
    )
    with pytest.raises(DocumentExtractionError) as exc_encrypted:
        analyze_document(encrypted_pdf)
    assert exc_encrypted.value.error.code == ErrorCode.EXTRACTION_FAILED
    assert exc_encrypted.value.error.details["reason"] == "password_protected"

    blank_pdf = tmp_path / "blank.pdf"
    _create_temp_pdf(blank_pdf, [""])
    with pytest.raises(DocumentExtractionError) as exc_blank:
        analyze_document(blank_pdf)
    assert exc_blank.value.error.code == ErrorCode.EXTRACTION_FAILED
    assert exc_blank.value.error.details["reason"] == "no_extractable_text"


def _create_scanned_page_pdf(path: Path, page_specs: list[tuple[str, bool]]) -> None:
    """Create a PDF where each page is either native text (is_scanned=False) or raster image (is_scanned=True)."""
    with pymupdf.open() as doc:
        for text, is_scanned in page_specs:
            if not is_scanned:
                page = doc.new_page()
                if text:
                    page.insert_text((72, 72), text)
                continue

            with pymupdf.open() as tmp_doc:
                tmp_page = tmp_doc.new_page()
                if text:
                    tmp_page.insert_text((72, 72), text, fontsize=18)
                png_bytes = tmp_page.get_pixmap(dpi=150).tobytes("png")

            page = doc.new_page()
            page.insert_image(page.rect, stream=png_bytes)
        doc.save(path)


def test_native_pdf_does_not_trigger_ocr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_if_called(*args, **kwargs):
        raise AssertionError("OCR should not be invoked for native PDFs")

    monkeypatch.setattr(document_agent, "_get_ocr_engine", _fail_if_called)

    native_pdf = tmp_path / "devis-sans-ocr.pdf"
    _create_temp_pdf(
        native_pdf,
        ["Reference: DEV-NOOCR\nDate du devis: 2026-11-18\nMontant total TTC: 1200 EUR\n"],
    )
    items = analyze_document(native_pdf)
    assert len(items) == 1
    assert items[0].attributes["extraction_method"] == "native_pdf"
    assert items[0].attributes["pages_ocred"] == []


def test_scanned_pdf_triggers_mocked_ocr_and_normalizes_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeOCR:
        def __call__(self, image_bytes: bytes):
            assert isinstance(image_bytes, bytes) and len(image_bytes) > 0
            return (
                [
                    ([[0, 0], [10, 0], [10, 10], [0, 10]], "Référence : DEV-SCAN-01", 0.96),
                    ([[0, 12], [10, 12], [10, 22], [0, 22]], "Date du devis : 2026 - 11 - 18", 0.95),
                    ([[0, 24], [10, 24], [10, 34], [0, 34]], "Zone : portiere gauche", 0.94),
                    ([[0, 36], [10, 36], [10, 46], [0, 46]], "Montant total TTC : 1 850,50 EUR", 0.97),
                ],
                0.01,
            )

    monkeypatch.setattr(document_agent, "_get_ocr_engine", lambda: FakeOCR())

    scanned_pdf = tmp_path / "devis-scanne.pdf"
    _create_scanned_page_pdf(scanned_pdf, [("Scanned image", True)])

    items = analyze_document(scanned_pdf)
    assert len(items) == 1
    ev = items[0]
    assert ev.evidence_id == "ev-pdf-devis-scanne"
    assert ev.source_ref == "devis-scanne.pdf#page=1"
    assert ev.attributes["extraction_method"] == "ocr_pdf"
    assert ev.attributes["page_count"] == 1
    assert ev.attributes["pages_extracted"] == [1]
    assert ev.attributes["pages_ocred"] == [1]
    assert ev.attributes["amount_eur"] == 1850.5
    assert ev.attributes["estimate_date"] == "2026-11-18"
    assert ev.attributes["reference"] == "DEV-SCAN-01"
    assert ev.attributes["zone"] == "portiere gauche"


def test_hybrid_pdf_combines_native_and_ocr_pages_and_validates_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeOCR:
        def __call__(self, image_bytes: bytes):
            return (
                [
                    ([[0, 0], [10, 0], [10, 10], [0, 10]], "Zone: pare-choc arriere", 0.95),
                    ([[0, 12], [10, 12], [10, 22], [0, 22]], "Montant total TTC: 1950 EUR", 0.96),
                ],
                0.01,
            )

    monkeypatch.setattr(document_agent, "_get_ocr_engine", lambda: FakeOCR())

    hybrid_pdf = tmp_path / "devis-hybride.pdf"
    _create_scanned_page_pdf(
        hybrid_pdf,
        [
            ("Reference: DEV-HYB-01\nDate du devis: 2026-11-19\n", False),
            ("Scanned page 2", True),
        ],
    )

    items = analyze_document(hybrid_pdf)
    assert len(items) == 1
    ev = items[0]
    assert ev.evidence_id == "ev-pdf-devis-hybride"
    assert ev.source_ref == "devis-hybride.pdf#pages=1-2"
    assert ev.attributes["extraction_method"] == "hybrid_pdf"
    assert ev.attributes["page_count"] == 2
    assert ev.attributes["pages_extracted"] == [1, 2]
    assert ev.attributes["pages_ocred"] == [2]
    assert ev.attributes["amount_eur"] == 1950.0
    assert ev.attributes["estimate_date"] == "2026-11-19"

    svg_ok = '<svg xmlns="http://www.w3.org/2000/svg"><text>Zone: arriere</text><rect fill="#dc4b4b"/></svg>'
    (tmp_path / "damage.svg").write_text(svg_ok, encoding="utf-8")

    dossier = normalize_claim_dict(
        {
            "claim_id": "CLM-HYB-001",
            "incident": {
                "date": "2026-11-17",
                "description": "Collision arriere avec devis hybride",
                "estimated_amount_eur": 1950,
            },
            "policy": {
                "policy_id": "POL-HYB",
                "effective_from": "2026-01-01",
                "effective_to": "2026-12-31",
                "coverage": ["collision_damage"],
                "deductible_eur": 350,
            },
            "attachments": ["devis-hybride.pdf", "damage.svg"],
        },
        tmp_path,
    )
    store = run_evidence_pipeline(dossier)
    ids = [item.evidence_id for item in store.evidences]
    assert len(ids) == len(set(ids))
    result = arbitrate_blind(store)
    assert result.coverage_decision == "covered"
    assert result.eligible_payout_eur == 1600.0
    validate_decision_citations(result.decision, store)


def test_ocr_failure_raises_controlled_extraction_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingOCR:
        def __call__(self, image_bytes: bytes):
            raise RuntimeError("ONNX inference crashed")

    monkeypatch.setattr(document_agent, "_get_ocr_engine", lambda: FailingOCR())

    scanned_pdf = tmp_path / "ocr-crash.pdf"
    _create_scanned_page_pdf(scanned_pdf, [("Scanned image", True)])

    with pytest.raises(DocumentExtractionError) as exc_info:
        analyze_document(scanned_pdf)
    assert exc_info.value.error.code == ErrorCode.EXTRACTION_FAILED
    assert exc_info.value.error.details["reason"] == "ocr_failed"
    assert exc_info.value.error.details["page"] == 1


def test_real_rapidocr_local_integration_on_scanned_pdf(tmp_path: Path) -> None:
    document_agent._get_ocr_engine.cache_clear()
    scanned_pdf = tmp_path / "devis-ocr-reel.pdf"
    _create_scanned_page_pdf(
        scanned_pdf,
        [
            (
                "Reference: DEV-REAL-01\n"
                "Date du devis: 2026-11-18\n"
                "Zone: aile avant\n"
                "Montant total TTC: 1750 EUR\n",
                True,
            )
        ],
    )

    items = analyze_document(scanned_pdf)
    assert len(items) == 1
    ev = items[0]
    assert ev.evidence_id == "ev-pdf-devis-ocr-reel"
    assert ev.source_ref == "devis-ocr-reel.pdf#page=1"
    assert ev.attributes["extraction_method"] == "ocr_pdf"
    assert ev.attributes["pages_ocred"] == [1]
    assert ev.attributes["amount_eur"] == 1750.0
    assert ev.attributes["estimate_date"] == "2026-11-18"


def _create_sharp_raster_image(path: Path, size: tuple[int, int] = (160, 120)) -> None:
    img = Image.new("RGB", size, color=(235, 235, 235))
    draw = ImageDraw.Draw(img)
    for x in range(10, size[0] - 10, 16):
        draw.rectangle([x, 15, x + 8, size[1] - 15], fill=(30, 60, 120), outline=(0, 0, 0))
    img.save(path)


@pytest.mark.parametrize("ext", ["png", "jpg", "jpeg", "webp"])
def test_raster_images_supported_formats_and_metadata(tmp_path: Path, ext: str) -> None:
    img_path = tmp_path / f"damage-photo.{ext}"
    _create_sharp_raster_image(img_path)

    items = analyze_image(img_path)
    assert len(items) == 1
    ev = items[0]
    assert ev.evidence_id == "ev-image-damage-photo"
    assert ev.source_type == "image"
    assert ev.source_ref == f"damage-photo.{ext}"
    assert ev.attributes["width"] == 160
    assert ev.attributes["height"] == 120
    assert ev.attributes["format"] == ext
    assert ev.attributes["color_mode"] == "RGB"
    assert isinstance(ev.attributes["blur_score"], float)
    assert ev.attributes["blur_score"] >= 100.0
    assert ev.attributes["is_blurry"] is False
    assert ev.attributes["severity"] == "unknown"
    assert ev.attributes["damage_detection_status"] == "not_evaluated"


def test_raster_image_quality_errors_and_blur_warning(tmp_path: Path) -> None:
    corrupted = tmp_path / "corrupted.jpg"
    corrupted.write_bytes(b"not-a-valid-jpeg-payload")
    with pytest.raises(ImageQualityError) as exc_corrupted:
        analyze_image(corrupted)
    assert exc_corrupted.value.error.code == ErrorCode.LOW_QUALITY
    assert exc_corrupted.value.error.details["reason"] == "corrupted_image"

    too_small = tmp_path / "tiny.png"
    _create_sharp_raster_image(too_small, size=(32, 32))
    with pytest.raises(ImageQualityError) as exc_small:
        analyze_image(too_small)
    assert exc_small.value.error.code == ErrorCode.LOW_QUALITY
    assert exc_small.value.error.details["reason"] == "too_small"

    uniform = tmp_path / "uniform.png"
    Image.new("RGB", (128, 128), color=(128, 128, 128)).save(uniform)
    with pytest.raises(ImageQualityError) as exc_uniform:
        analyze_image(uniform)
    assert exc_uniform.value.error.code == ErrorCode.LOW_QUALITY
    assert exc_uniform.value.error.details["reason"] == "uniform_image"

    blurry = tmp_path / "blurry.png"
    sharp_tmp = tmp_path / "sharp_tmp.png"
    _create_sharp_raster_image(sharp_tmp, size=(160, 120))
    with Image.open(sharp_tmp) as src:
        src.filter(ImageFilter.GaussianBlur(radius=6)).save(blurry)

    blurry_items = analyze_image(blurry)
    assert len(blurry_items) == 1
    bev = blurry_items[0]
    assert bev.attributes["is_blurry"] is True
    assert bev.attributes["quality_warning"] == "blurry"
    assert bev.attributes["blur_score"] < 100.0
    assert bev.attributes["severity"] == "unknown"
    assert bev.attributes["damage_detection_status"] == "not_evaluated"


def test_raster_image_end_to_end_pipeline_and_citations(tmp_path: Path) -> None:
    photo = tmp_path / "constat-photo.jpg"
    _create_sharp_raster_image(photo)
    devis = tmp_path / "devis.txt"
    devis.write_text(
        "Reference: DEV-IMG-01\nDate du devis: 2026-11-18\nZone: pare-choc\nMontant total TTC: 1400 EUR\n",
        encoding="utf-8",
    )

    dossier = normalize_claim_dict(
        {
            "claim_id": "CLM-IMG-001",
            "incident": {
                "date": "2026-11-17",
                "description": "Collision avec photo raster",
                "estimated_amount_eur": 1400,
            },
            "policy": {
                "policy_id": "POL-IMG",
                "effective_from": "2026-01-01",
                "effective_to": "2026-12-31",
                "coverage": ["collision_damage"],
                "deductible_eur": 200,
            },
            "attachments": ["constat-photo.jpg", "devis.txt"],
        },
        tmp_path,
    )
    store = run_evidence_pipeline(dossier)
    ids = [ev.evidence_id for ev in store.evidences]
    assert len(ids) == len(set(ids))
    assert "ev-image-constat-photo" in ids
    result = arbitrate_blind(store)
    assert result.coverage_decision == "covered"
    assert result.eligible_payout_eur == 1200.0
    validate_decision_citations(result.decision, store)


def test_raster_image_decompression_bomb_eof_and_opencv_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    photo = tmp_path / "bomb-check.png"
    _create_sharp_raster_image(photo, size=(160, 120))

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(ImageQualityError) as exc_bomb:
        analyze_image(photo)
    assert exc_bomb.value.error.code == ErrorCode.LOW_QUALITY
    assert exc_bomb.value.error.details["reason"] == "decompression_bomb"
    monkeypatch.undo()

    def _raise_eof(*args, **kwargs):
        raise EOFError("Truncated image stream")

    monkeypatch.setattr(image_agent.Image, "open", _raise_eof)
    with pytest.raises(ImageQualityError) as exc_eof:
        analyze_image(photo)
    assert exc_eof.value.error.code == ErrorCode.LOW_QUALITY
    assert exc_eof.value.error.details["reason"] == "corrupted_image"
    monkeypatch.undo()

    def _raise_cv2(*args, **kwargs):
        raise cv2.error("Simulated Laplacian failure")

    monkeypatch.setattr(image_agent.cv2, "Laplacian", _raise_cv2)
    with pytest.raises(ImageQualityError) as exc_cv2:
        analyze_image(photo)
    assert exc_cv2.value.error.code == ErrorCode.LOW_QUALITY
    assert exc_cv2.value.error.details["reason"] == "opencv_error"


def test_raster_image_exif_metadata_and_visual_metrics(tmp_path: Path) -> None:
    jpg_with_exif = tmp_path / "photo-exif.jpg"
    img = Image.new("RGB", (160, 120), color=(230, 230, 230))
    draw = ImageDraw.Draw(img)
    for x in range(10, 150, 16):
        draw.rectangle([x, 15, x + 8, 105], fill=(30, 60, 120), outline=(0, 0, 0))

    exif = Image.Exif()
    exif[ExifTags.Base.Make] = "Apple"
    exif[ExifTags.Base.Model] = "iPhone 15"
    exif[ExifTags.Base.Software] = "iOS 18.1"
    exif[ExifTags.Base.DateTime] = "2026:11:18 14:22:10"
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = "2026:11:17 09:15:00"
    exif.get_ifd(ExifTags.IFD.GPSInfo)[1] = "N"
    exif.get_ifd(ExifTags.IFD.GPSInfo)[2] = (48.0, 51.0, 24.0)
    img.save(jpg_with_exif, exif=exif)

    items = analyze_image(jpg_with_exif)
    assert len(items) == 1
    ev = items[0]
    attrs = ev.attributes
    assert attrs["exif_date"] == "2026-11-17"
    assert attrs["exif_datetime_original"] == "2026:11:17 09:15:00"
    assert attrs["exif_datetime"] == "2026:11:18 14:22:10"
    assert attrs["camera_make"] == "Apple"
    assert attrs["camera_model"] == "iPhone 15"
    assert attrs["software"] == "iOS 18.1"
    assert attrs["has_gps"] is True
    assert "GPSLatitude" not in attrs
    assert "gps_latitude" not in attrs
    assert "48" not in str(attrs)
    assert 0.0 <= attrs["brightness_mean"] <= 255.0
    assert attrs["contrast_std"] > 0.0
    assert 0.0 <= attrs["edge_density"] <= 1.0
    assert attrs["severity"] == "unknown"
    assert attrs["damage_detection_status"] == "not_evaluated"

    png_no_exif = tmp_path / "photo-no-exif.png"
    _create_sharp_raster_image(png_no_exif)
    png_attrs = analyze_image(png_no_exif)[0].attributes
    assert png_attrs["exif_date"] is None
    assert png_attrs["exif_datetime_original"] is None
    assert png_attrs["exif_datetime"] is None
    assert png_attrs["camera_make"] is None
    assert png_attrs["camera_model"] is None
    assert png_attrs["software"] is None
    assert png_attrs["has_gps"] is False
    assert 0.0 <= png_attrs["brightness_mean"] <= 255.0
    assert png_attrs["contrast_std"] > 0.0
    assert 0.0 <= png_attrs["edge_density"] <= 1.0


def test_raster_image_malformed_exif_and_invalid_date_are_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jpg_bad_date = tmp_path / "bad-exif-date.jpg"
    img = Image.new("RGB", (160, 120), color=(230, 230, 230))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 140, 100], fill=(20, 20, 20))
    exif = Image.Exif()
    exif[ExifTags.Base.DateTime] = "0000:00:00 00:00:00"
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = "not-a-date"
    img.save(jpg_bad_date, exif=exif)

    attrs = analyze_image(jpg_bad_date)[0].attributes
    assert attrs["exif_date"] is None
    assert attrs["exif_datetime_original"] == "not-a-date"
    assert attrs["exif_datetime"] == "0000:00:00 00:00:00"
    assert attrs["has_gps"] is False

    def _broken_getexif(self):
        raise ValueError("Corrupted EXIF header")

    monkeypatch.setattr(Image.Image, "getexif", _broken_getexif)
    fallback_attrs = analyze_image(jpg_bad_date)[0].attributes
    assert fallback_attrs["exif_date"] is None
    assert fallback_attrs["has_gps"] is False


def _write_claim_estimate(path: Path, zone: str = "pare-choc avant", amount: int = 1400) -> None:
    path.write_text(
        f"Reference: DEV-CROSS-01\nDate du devis: 2026-11-18\nZone: {zone}\nMontant total TTC: {amount} EUR\n",
        encoding="utf-8",
    )


def _run_cross_check_claim(tmp_path: Path, claim_id: str, attachments: list[str]):
    dossier = normalize_claim_dict(
        {
            "claim_id": claim_id,
            "incident": {
                "date": "2026-11-17",
                "description": "Collision avec controles croises",
                "estimated_amount_eur": 1400,
            },
            "policy": {
                "policy_id": "POL-CROSS",
                "effective_from": "2026-01-01",
                "effective_to": "2026-12-31",
                "coverage": ["collision_damage"],
                "deductible_eur": 200,
            },
            "attachments": attachments,
        },
        tmp_path,
    )
    store = run_evidence_pipeline(dossier)
    result = arbitrate_blind(store)
    validate_decision_citations(result.decision, store)
    return store, result


def test_cross_check_exif_earlier_than_incident_triggers_human_review(tmp_path: Path) -> None:
    photo = tmp_path / "photo-ancienne.jpg"
    img = Image.new("RGB", (160, 120), color=(230, 230, 230))
    draw = ImageDraw.Draw(img)
    for x in range(10, 150, 16):
        draw.rectangle([x, 15, x + 8, 105], fill=(30, 60, 120), outline=(0, 0, 0))
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = "2026:10:01 10:00:00"
    img.save(photo, exif=exif)

    devis = tmp_path / "devis.txt"
    _write_claim_estimate(devis)

    store, result = _run_cross_check_claim(tmp_path, "CLM-CROSS-EXIF", ["photo-ancienne.jpg", "devis.txt"])
    assert store.fraud.score == 0.2
    assert store.consistency.status == "ambiguous"
    assert any("ev-image-photo-ancienne" in issue for issue in store.consistency.issues)
    assert result.route == "human_review"
    assert result.fraud_risk != "high"
    assert result.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW


def test_cross_check_missing_exif_has_no_penalty(tmp_path: Path) -> None:
    photo = tmp_path / "photo-sans-exif.png"
    _create_sharp_raster_image(photo)
    devis = tmp_path / "devis.txt"
    _write_claim_estimate(devis)

    store, result = _run_cross_check_claim(tmp_path, "CLM-CROSS-NOEXIF", ["photo-sans-exif.png", "devis.txt"])
    assert store.fraud.score == 0.05
    assert store.consistency.status == "consistent"
    assert store.consistency.issues == []
    assert result.coverage_decision == "covered"
    assert result.route == "automatic"


def test_cross_check_blurry_image_triggers_human_review_without_fraud_penalty(tmp_path: Path) -> None:
    sharp_tmp = tmp_path / "sharp_src.png"
    blurry = tmp_path / "photo-floue.png"
    _create_sharp_raster_image(sharp_tmp)
    with Image.open(sharp_tmp) as src:
        src.filter(ImageFilter.GaussianBlur(radius=6)).save(blurry)

    devis = tmp_path / "devis.txt"
    _write_claim_estimate(devis)

    store, result = _run_cross_check_claim(tmp_path, "CLM-CROSS-BLUR", ["photo-floue.png", "devis.txt"])
    assert store.fraud.score == 0.05
    assert store.consistency.status == "ambiguous"
    assert any("ev-image-photo-floue" in issue for issue in store.consistency.issues)
    assert result.route == "human_review"
    assert result.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW


def test_cross_check_zone_directional_opposition_and_partial_compatibility(tmp_path: Path) -> None:
    svg_front = tmp_path / "zone-avant.svg"
    svg_front.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><text>Zone: avant</text><rect fill="#dc4b4b"/></svg>',
        encoding="utf-8",
    )
    devis_rear = tmp_path / "devis-arriere.txt"
    _write_claim_estimate(devis_rear, zone="pare-choc arrière")

    store_opp, result_opp = _run_cross_check_claim(
        tmp_path, "CLM-CROSS-OPP", ["zone-avant.svg", "devis-arriere.txt"]
    )
    assert store_opp.fraud.score == 0.05
    assert store_opp.consistency.status == "ambiguous"
    assert any(
        "ev-pdf-devis-arriere" in issue and "ev-image-zone-avant" in issue
        for issue in store_opp.consistency.issues
    )
    assert result_opp.route == "human_review"
    assert result_opp.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW

    svg_partial = tmp_path / "zone-partielle.svg"
    svg_partial.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><text>Zone: portiere avant gauche</text><rect fill="#dc4b4b"/></svg>',
        encoding="utf-8",
    )
    devis_multi = tmp_path / "devis-multi.txt"
    _write_claim_estimate(devis_multi, zone="aile avant gauche et portiere avant gauche")

    store_ok, result_ok = _run_cross_check_claim(
        tmp_path, "CLM-CROSS-OK", ["zone-partielle.svg", "devis-multi.txt"]
    )
    assert store_ok.fraud.score == 0.05
    assert store_ok.consistency.status == "consistent"
    assert store_ok.consistency.issues == []
    assert result_ok.coverage_decision == "covered"
    assert result_ok.route == "automatic"


def test_policy_coverage_limit_present_and_absent(tmp_path: Path) -> None:
    photo = tmp_path / "photo.png"
    _create_sharp_raster_image(photo)
    devis = tmp_path / "devis.txt"
    _write_claim_estimate(devis)

    base_policy = {
        "policy_id": "POL-LIM",
        "effective_from": "2026-01-01",
        "effective_to": "2026-12-31",
        "coverage": ["collision_damage"],
        "deductible_eur": 300,
    }
    dossier_without = normalize_claim_dict(
        {
            "claim_id": "CLM-LIM-0",
            "incident": {"date": "2026-11-17", "description": "Collision", "estimated_amount_eur": 1400},
            "policy": dict(base_policy),
            "attachments": ["photo.png", "devis.txt"],
        },
        tmp_path,
    )
    assert dossier_without.policy.coverage_limit_eur is None
    store_without = run_evidence_pipeline(dossier_without)
    pol_ev_without = next(ev for ev in store_without.evidences if ev.evidence_id == "ev-contract-policy-status")
    assert "coverage_limit_eur" not in pol_ev_without.attributes
    assert pol_ev_without.attributes["coverage_status"] == "covered"

    dossier_with = normalize_claim_dict(
        {
            "claim_id": "CLM-LIM-1",
            "incident": {"date": "2026-11-17", "description": "Collision", "estimated_amount_eur": 1400},
            "policy": {**base_policy, "coverage_limit_eur": 5000},
            "attachments": ["photo.png", "devis.txt"],
        },
        tmp_path,
    )
    assert dossier_with.policy.coverage_limit_eur == 5000.0
    store_with = run_evidence_pipeline(dossier_with)
    pol_ev_with = next(ev for ev in store_with.evidences if ev.evidence_id == "ev-contract-policy-status")
    assert pol_ev_with.attributes["coverage_limit_eur"] == 5000.0
    result_with = arbitrate_blind(store_with)
    validate_decision_citations(result_with.decision, store_with)


def test_duplicate_contract_clauses_raise_extraction_error(tmp_path: Path) -> None:
    dup_contract = tmp_path / "dup-contract.md"
    dup_contract.write_text(
        "# Policy\n"
        "## Clause C-01 - Collision\nFirst definition.\n"
        "## Clause C-01 - Collision Duplicate\nSecond definition.\n",
        encoding="utf-8",
    )
    with pytest.raises(ContractExtractionError) as exc_info:
        load_contract_clauses(dup_contract)
    assert exc_info.value.error.code == ErrorCode.EXTRACTION_FAILED
    assert exc_info.value.error.details["reason"] == "duplicate_clause"
    assert exc_info.value.error.details["clause_id"] == "C-01"


@pytest.mark.parametrize(
    "policy_override",
    [
        {"coverage": []},
        {"effective_from": "2026-12-31", "effective_to": "2026-01-01"},
        {"effective_from": "not-a-date", "effective_to": "2026-12-31"},
        {"deductible_eur": -150},
    ],
)
def test_ambiguous_or_incoherent_policy_routes_to_human_review(
    tmp_path: Path, policy_override: dict
) -> None:
    photo = tmp_path / "photo.png"
    _create_sharp_raster_image(photo)
    devis = tmp_path / "devis.txt"
    _write_claim_estimate(devis)

    policy = {
        "policy_id": "POL-BAD",
        "effective_from": "2026-01-01",
        "effective_to": "2026-12-31",
        "coverage": ["collision_damage"],
        "deductible_eur": 300,
        **policy_override,
    }
    dossier = normalize_claim_dict(
        {
            "claim_id": "CLM-POL-AMB",
            "incident": {"date": "2026-11-17", "description": "Collision", "estimated_amount_eur": 1400},
            "policy": policy,
            "attachments": ["photo.png", "devis.txt"],
        },
        tmp_path,
    )
    store = run_evidence_pipeline(dossier)
    pol_ev = next(ev for ev in store.evidences if ev.evidence_id == "ev-contract-policy-status")
    assert pol_ev.attributes["policy_is_ambiguous"] is True
    assert pol_ev.attributes["coverage_status"] == "ambiguous_policy"
    assert len(pol_ev.attributes["policy_audit_issues"]) >= 1
    assert not any(ev.evidence_id == "ev-contract-c-05" for ev in store.evidences)

    result = arbitrate_blind(store)
    assert result.coverage_decision == "undetermined"
    assert result.route == "human_review"
    assert result.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW
    validate_decision_citations(result.decision, store)


def test_out_of_effective_dates_does_not_select_c05_and_routes_to_human_review(tmp_path: Path) -> None:
    photo = tmp_path / "photo.png"
    _create_sharp_raster_image(photo)
    devis = tmp_path / "devis.txt"
    _write_claim_estimate(devis)

    dossier = normalize_claim_dict(
        {
            "claim_id": "CLM-OUT-DATES",
            "incident": {"date": "2026-11-17", "description": "Collision", "estimated_amount_eur": 1400},
            "policy": {
                "policy_id": "POL-EXPIRED",
                "effective_from": "2025-01-01",
                "effective_to": "2025-12-31",
                "coverage": ["collision_damage"],
                "deductible_eur": 300,
            },
            "attachments": ["photo.png", "devis.txt"],
        },
        tmp_path,
    )
    store = run_evidence_pipeline(dossier)
    pol_ev = next(ev for ev in store.evidences if ev.evidence_id == "ev-contract-policy-status")
    assert pol_ev.attributes["within_effective_dates"] is False
    assert pol_ev.attributes["coverage_status"] == "out_of_effective_dates"
    assert not any(ev.evidence_id == "ev-contract-c-05" for ev in store.evidences)

    result = arbitrate_blind(store)
    assert result.coverage_decision == "undetermined"
    assert result.route == "human_review"
    assert result.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW
    assert "C-05" not in result.required_citations
    validate_decision_citations(result.decision, store)


@pytest.mark.parametrize(
    ("incident_type", "policy_coverages", "expected_cov_name"),
    [
        ("collision", ["collision_damage"], "collision_damage"),
        ("theft", ["theft"], "theft"),
        ("glass", ["glass"], "glass"),
        ("third_party_liability", ["third_party_liability"], "third_party_liability"),
    ],
)
def test_multi_risk_coverages_supported_when_subscribed(
    tmp_path: Path, incident_type: str, policy_coverages: list[str], expected_cov_name: str
) -> None:
    photo = tmp_path / "photo.png"
    _create_sharp_raster_image(photo)
    devis = tmp_path / "devis.txt"
    _write_claim_estimate(devis, amount=1400)

    dossier = normalize_claim_dict(
        {
            "claim_id": f"CLM-COV-{incident_type}",
            "incident": {
                "date": "2026-11-17",
                "type": incident_type,
                "description": f"Sinistre {incident_type}",
                "estimated_amount_eur": 1400,
            },
            "policy": {
                "policy_id": "POL-MULTI-RISK",
                "effective_from": "2026-01-01",
                "effective_to": "2026-12-31",
                "coverage": policy_coverages,
                "deductible_eur": 200,
            },
            "attachments": ["photo.png", "devis.txt"],
        },
        tmp_path,
    )
    store = run_evidence_pipeline(dossier)
    pol_ev = next(ev for ev in store.evidences if ev.evidence_id == "ev-contract-policy-status")
    assert pol_ev.attributes["applicable_coverage"] == expected_cov_name
    assert pol_ev.attributes["has_applicable_coverage"] is True
    assert pol_ev.attributes["coverage_status"] == "covered"

    result = arbitrate_blind(store)
    assert result.coverage_decision == "covered"
    assert result.route == "automatic"
    assert result.eligible_payout_eur == 1200.0
    assert list(result.required_citations) == ["C-01", "C-05"]
    assert len(result.decision.citations) == 2
    validate_decision_citations(result.decision, store)


def test_absent_coverage_is_not_covered_and_unknown_type_is_human_review(tmp_path: Path) -> None:
    photo = tmp_path / "photo.png"
    _create_sharp_raster_image(photo)
    devis = tmp_path / "devis.txt"
    _write_claim_estimate(devis, amount=1400)

    dossier_absent = normalize_claim_dict(
        {
            "claim_id": "CLM-ABSENT-THEFT",
            "incident": {
                "date": "2026-11-17",
                "type": "theft",
                "description": "Vol declare sans garantie vol",
                "estimated_amount_eur": 1400,
            },
            "policy": {
                "policy_id": "POL-COLLISION-ONLY",
                "effective_from": "2026-01-01",
                "effective_to": "2026-12-31",
                "coverage": ["collision_damage"],
                "deductible_eur": 300,
            },
            "attachments": ["photo.png", "devis.txt"],
        },
        tmp_path,
    )
    store_absent = run_evidence_pipeline(dossier_absent)
    result_absent = arbitrate_blind(store_absent)
    assert result_absent.coverage_decision == "not_covered"
    assert result_absent.route == "automatic"
    assert list(result_absent.required_citations) == ["C-02"]
    validate_decision_citations(result_absent.decision, store_absent)

    dossier_unknown = normalize_claim_dict(
        {
            "claim_id": "CLM-UNKNOWN-TYPE",
            "incident": {
                "date": "2026-11-17",
                "type": "hailstorm",
                "description": "Dommage grele non mappe",
                "estimated_amount_eur": 1400,
            },
            "policy": {
                "policy_id": "POL-COLLISION-ONLY",
                "effective_from": "2026-01-01",
                "effective_to": "2026-12-31",
                "coverage": ["collision_damage"],
                "deductible_eur": 300,
            },
            "attachments": ["photo.png", "devis.txt"],
        },
        tmp_path,
    )
    store_unknown = run_evidence_pipeline(dossier_unknown)
    pol_ev_unknown = next(ev for ev in store_unknown.evidences if ev.evidence_id == "ev-contract-policy-status")
    assert pol_ev_unknown.attributes["coverage_determinable"] is False
    result_unknown = arbitrate_blind(store_unknown)
    assert result_unknown.coverage_decision == "undetermined"
    assert result_unknown.route == "human_review"
    assert result_unknown.decision.error_state == ErrorCode.NEEDS_HUMAN_REVIEW
    validate_decision_citations(result_unknown.decision, store_unknown)


@pytest.mark.parametrize(
    ("limit_eur", "expected_payout"),
    [
        (900, 900.0),
        (5000, 1200.0),
        (None, 1200.0),
    ],
)
def test_coverage_limit_applied_to_eligible_payout(
    tmp_path: Path, limit_eur: int | None, expected_payout: float
) -> None:
    photo = tmp_path / "photo.png"
    _create_sharp_raster_image(photo)
    devis = tmp_path / "devis.txt"
    _write_claim_estimate(devis, amount=1400)

    policy: dict = {
        "policy_id": "POL-CAP",
        "effective_from": "2026-01-01",
        "effective_to": "2026-12-31",
        "coverage": ["collision_damage"],
        "deductible_eur": 200,
    }
    if limit_eur is not None:
        policy["coverage_limit_eur"] = limit_eur

    dossier = normalize_claim_dict(
        {
            "claim_id": f"CLM-CAP-{limit_eur}",
            "incident": {
                "date": "2026-11-17",
                "type": "collision",
                "description": "Collision avec plafond",
                "estimated_amount_eur": 1400,
            },
            "policy": policy,
            "attachments": ["photo.png", "devis.txt"],
        },
        tmp_path,
    )
    store = run_evidence_pipeline(dossier)
    result = arbitrate_blind(store)
    assert result.coverage_decision == "covered"
    assert result.eligible_payout_eur == expected_payout
    validate_decision_citations(result.decision, store)


def test_missing_required_contract_clause_raises_extraction_error(tmp_path: Path) -> None:
    incomplete_contract = tmp_path / "incomplete-contract.md"
    incomplete_contract.write_text(
        "# Policy\n## Clause C-01 - Collision\nCollision covered.\n",
        encoding="utf-8",
    )
    dossier = load_sample_claim(SAMPLE_CLAIM_DIR)
    with pytest.raises(ContractExtractionError) as exc_info:
        analyze_contract(
            dossier=dossier,
            has_repair_estimate=True,
            consistency_status="consistent",
            contract_path=incomplete_contract,
        )
    assert exc_info.value.error.code == ErrorCode.EXTRACTION_FAILED
    assert exc_info.value.error.details["clause_id"] == "C-05"


def test_deductible_exceeding_estimate_floors_payout_at_zero_and_standard_export(tmp_path: Path) -> None:
    photo = tmp_path / "photo.png"
    _create_sharp_raster_image(photo)
    devis = tmp_path / "devis.txt"
    _write_claim_estimate(devis, amount=400)

    dossier = normalize_claim_dict(
        {
            "claim_id": "CLM-ZERO-PAYOUT",
            "incident": {
                "date": "2026-11-17",
                "type": "collision",
                "description": "Petit choc sous franchise",
                "estimated_amount_eur": 400,
            },
            "policy": {
                "policy_id": "POL-HIGH-DED",
                "effective_from": "2026-01-01",
                "effective_to": "2026-12-31",
                "coverage": ["collision_damage"],
                "deductible_eur": 600,
                "coverage_limit_eur": 2000,
            },
            "attachments": ["photo.png", "devis.txt"],
        },
        tmp_path,
    )
    store = run_evidence_pipeline(dossier)
    result = arbitrate_blind(store)
    assert result.coverage_decision == "covered"
    assert result.route == "automatic"
    assert result.eligible_payout_eur == 0.0
    assert len(result.decision.citations) == 2
    validate_decision_citations(result.decision, store)

    exported = to_standard_decision_dict(result, store)
    assert exported["eligible_amount_eur"] == 0.0
    assert exported["decision"] == "covered"
    assert "C-01" in exported["citations"]
    assert "C-05" in exported["citations"]
    assert "ev-contract-policy-status" in exported["citations"]


def test_multi_estimate_dates_and_no_double_counting(tmp_path: Path) -> None:
    photo = tmp_path / "photo.png"
    _create_sharp_raster_image(photo)

    devis_1 = tmp_path / "devis-1.txt"
    devis_1.write_text(
        "Reference: DEV-1\nDate du devis: 2026-11-18\nZone: avant\nMontant total TTC: 1400 EUR\n",
        encoding="utf-8",
    )
    devis_2 = tmp_path / "devis-2.txt"
    devis_2.write_text(
        "Reference: DEV-2\nDate du devis: 2026-11-10\nZone: avant\nMontant total TTC: 1450 EUR\n",
        encoding="utf-8",
    )

    store, result = _run_cross_check_claim(tmp_path, "CLM-MULTI-DATE", ["photo.png", "devis-1.txt", "devis-2.txt"])
    assert store.fraud.score == 0.45
    assert store.consistency.status == "ambiguous"
    assert any("ev-pdf-devis-2" in issue for issue in store.consistency.issues)
    assert result.route == "human_review"

    devis_1.write_text(
        "Reference: DEV-1\nDate du devis: 2026-11-09\nZone: avant\nMontant total TTC: 1400 EUR\n",
        encoding="utf-8",
    )
    store_both, _ = _run_cross_check_claim(tmp_path, "CLM-MULTI-DATE-2", ["photo.png", "devis-1.txt", "devis-2.txt"])
    assert store_both.fraud.score == 0.45


def test_multi_estimate_contradictory_amounts_detected(tmp_path: Path) -> None:
    photo = tmp_path / "photo.png"
    _create_sharp_raster_image(photo)

    devis_1 = tmp_path / "devis-1.txt"
    devis_1.write_text(
        "Reference: DEV-A\nDate du devis: 2026-11-18\nZone: avant\nMontant total TTC: 1400 EUR\n",
        encoding="utf-8",
    )
    devis_2 = tmp_path / "devis-2.txt"
    devis_2.write_text(
        "Reference: DEV-B\nDate du devis: 2026-11-19\nZone: avant\nMontant total TTC: 3200 EUR\n",
        encoding="utf-8",
    )

    store, result = _run_cross_check_claim(tmp_path, "CLM-MULTI-AMT", ["photo.png", "devis-1.txt", "devis-2.txt"])
    assert store.fraud.score == 0.75
    assert store.consistency.status == "inconsistent"
    assert any("ev-pdf-devis-1" in s and "ev-pdf-devis-2" in s for s in store.fraud.signals)
    assert result.route == "fraud_review"
    assert result.fraud_risk == "high"


def test_duplicate_binary_files_and_distinct_files(tmp_path: Path) -> None:
    photo_a = tmp_path / "photo-a.png"
    photo_b = tmp_path / "photo-b.png"
    _create_sharp_raster_image(photo_a, size=(160, 120))
    photo_b.write_bytes(photo_a.read_bytes())

    devis = tmp_path / "devis.txt"
    _write_claim_estimate(devis)

    store_dup, result_dup = _run_cross_check_claim(tmp_path, "CLM-DUP", ["photo-a.png", "photo-b.png", "devis.txt"])
    assert store_dup.fraud.score == 0.2
    assert store_dup.consistency.status == "ambiguous"
    assert any("ev-image-photo-a" in s and "ev-image-photo-b" in s for s in store_dup.fraud.signals)
    assert result_dup.route == "human_review"
    assert result_dup.fraud_risk != "high"

    photo_diff = tmp_path / "photo-c.png"
    _create_sharp_raster_image(photo_diff, size=(180, 120))
    store_ok, result_ok = _run_cross_check_claim(tmp_path, "CLM-NODUP", ["photo-a.png", "photo-c.png", "devis.txt"])
    assert store_ok.fraud.score == 0.05
    assert store_ok.consistency.status == "consistent"
    assert result_ok.route == "automatic"


def test_declared_at_chronology_and_missing_or_invalid_dates(tmp_path: Path) -> None:
    photo = tmp_path / "photo.png"
    _create_sharp_raster_image(photo)
    devis = tmp_path / "devis.txt"
    _write_claim_estimate(devis)

    base_payload = {
        "incident": {"date": "2026-11-17", "description": "Collision", "estimated_amount_eur": 1400},
        "policy": {
            "policy_id": "POL-DECL",
            "effective_from": "2026-01-01",
            "effective_to": "2026-12-31",
            "coverage": ["collision_damage"],
            "deductible_eur": 200,
        },
        "attachments": ["photo.png", "devis.txt"],
    }

    dossier_early = normalize_claim_dict(
        {"claim_id": "CLM-DECL-EARLY", "declared_at": "2026-11-15T10:00:00Z", **base_payload},
        tmp_path,
    )
    store_early = run_evidence_pipeline(dossier_early)
    assert store_early.fraud.score == 0.35
    assert store_early.consistency.status == "ambiguous"
    result_early = arbitrate_blind(store_early)
    assert result_early.route == "human_review"
    validate_decision_citations(result_early.decision, store_early)

    for bad_declared in (None, "not-a-valid-date", "2026-99-99T00:00:00Z"):
        dossier_safe = normalize_claim_dict(
            {"claim_id": "CLM-DECL-SAFE", "declared_at": bad_declared, **base_payload},
            tmp_path,
        )
        store_safe = run_evidence_pipeline(dossier_safe)
        assert store_safe.fraud.score == 0.05
        assert store_safe.consistency.status == "consistent"


def test_inaccessible_attachment_during_hash_does_not_crash_or_penalize(tmp_path: Path) -> None:
    dossier = NormalizedClaimDossier(
        claim_id="CLM-INACC",
        domain="auto",
        incident_date="2026-11-17",
        incident_type="collision",
        incident_description="Collision",
        estimated_amount_eur=1400.0,
        policy=NormalizedPolicy(
            policy_id="POL-1",
            effective_from="2026-01-01",
            effective_to="2026-12-31",
            coverages=("collision_damage",),
            deductible_eur=200.0,
        ),
        attachments=(
            ClassifiedAttachment(modality="image", path=tmp_path / "missing-1.png", declared_ref="missing-1.png"),
            ClassifiedAttachment(modality="image", path=tmp_path / "missing-2.png", declared_ref="missing-2.png"),
            ClassifiedAttachment(modality="pdf", path=tmp_path / "missing.txt", declared_ref="missing.txt"),
        ),
    )
    evidences = [
        EvidenceItem(evidence_id="ev-image-1", source_type="image", claim="Img 1", confidence=0.8),
        EvidenceItem(evidence_id="ev-image-2", source_type="image", claim="Img 2", confidence=0.8),
        EvidenceItem(
            evidence_id="ev-pdf-1",
            source_type="pdf",
            claim="Devis",
            confidence=0.99,
            attributes={"amount_eur": 1400.0, "estimate_date": "2026-11-18"},
        ),
    ]
    fraud, consistency = assess_fraud_and_consistency(dossier, evidences)
    assert fraud.score == 0.05
    assert consistency.status == "consistent"


def test_fraud_signals_standardized_explainability_and_real_evidence_ids(tmp_path: Path) -> None:
    import re

    photo = tmp_path / "photo-early.jpg"
    img = Image.new("RGB", (160, 120), color=(230, 230, 230))
    draw = ImageDraw.Draw(img)
    for x in range(10, 150, 16):
        draw.rectangle([x, 15, x + 8, 105], fill=(30, 60, 120), outline=(0, 0, 0))
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = "2026:10:15 08:00:00"
    img.save(photo, exif=exif)

    devis = tmp_path / "devis-suspect.txt"
    devis.write_text(
        "Reference: DEV-EXP\nDate du devis: 2026-11-10\nZone: avant\nMontant total TTC: 3000 EUR\n",
        encoding="utf-8",
    )

    store, _ = _run_cross_check_claim(tmp_path, "CLM-EXPLAIN-01", ["photo-early.jpg", "devis-suspect.txt"])
    known_ids = {ev.evidence_id for ev in store.evidences}

    delta_re = re.compile(r"\[\+(\d+\.\d{2})\]")
    qual_re = re.compile(r"\[(Fait observé|Signal de suspicion)\]")
    ev_id_re = re.compile(r"\bev-[a-z0-9-]+\b")

    total_delta = 0.0
    for sig in store.fraud.signals:
        delta_match = delta_re.search(sig)
        assert delta_match is not None
        assert qual_re.search(sig) is not None
        total_delta += float(delta_match.group(1))
        referenced = ev_id_re.findall(sig)
        assert len(referenced) >= 1
        assert all(ev_id in known_ids for ev_id in referenced)

    assert round(min(1.0, 0.05 + total_delta), 2) == store.fraud.score
    assert any("[FRD_ESTIMATE_BEFORE_INCIDENT]" in s and "[Fait observé]" in s for s in store.fraud.signals)
    assert any("[FRD_AMOUNT_DISCREPANCY]" in s and "[Fait observé]" in s for s in store.fraud.signals)
    assert any("[FRD_EXIF_BEFORE_INCIDENT]" in s and "[Signal de suspicion]" in s for s in store.fraud.signals)


def test_explainability_never_invents_evidence_ids_when_evidences_missing(tmp_path: Path) -> None:
    dossier = NormalizedClaimDossier(
        claim_id="CLM-NO-FORM",
        domain="auto",
        incident_date="2026-11-17",
        incident_type="collision",
        incident_description="Collision",
        estimated_amount_eur=1400.0,
        policy=NormalizedPolicy(
            policy_id="POL-1",
            effective_from="2026-01-01",
            effective_to="2026-12-31",
            coverages=("collision_damage",),
            deductible_eur=200.0,
        ),
        attachments=(),
        declared_at="2026-11-15T10:00:00Z",
    )
    fraud, consistency = assess_fraud_and_consistency(dossier, [])
    assert fraud.score == 0.35
    assert consistency.status == "ambiguous"
    assert any("[FRD_DECLARED_BEFORE_INCIDENT]" in s and "aucun Evidence ID disponible" in s for s in fraud.signals)
    assert not any("ev-" in s for s in fraud.signals)


def test_blurry_image_distinguished_from_fraud_signals(tmp_path: Path) -> None:
    sharp_tmp = tmp_path / "sharp_src.png"
    blurry = tmp_path / "photo-floue.png"
    _create_sharp_raster_image(sharp_tmp)
    with Image.open(sharp_tmp) as src:
        src.filter(ImageFilter.GaussianBlur(radius=6)).save(blurry)

    devis = tmp_path / "devis.txt"
    _write_claim_estimate(devis)

    store, result = _run_cross_check_claim(tmp_path, "CLM-BLUR-EXPL", ["photo-floue.png", "devis.txt"])
    assert store.fraud.score == 0.05
    assert any("[FRD_NONE]" in s and "[+0.00]" in s for s in store.fraud.signals)
    assert any("ev-image-photo-floue" in issue for issue in store.consistency.issues)
    assert result.route == "human_review"

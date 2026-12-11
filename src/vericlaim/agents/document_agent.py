"""Document specialist agent parsing repair estimates (TXT, MD, native PDF, and scanned PDF)."""

from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import pymupdf
from rapidocr_onnxruntime import RapidOCR

from vericlaim.schemas import ErrorCode, EvidenceItem
from vericlaim.validation import VeriClaimValidationError

_AMOUNT_RE = re.compile(
    r"Montant\s+total\s+TTC\s*[:\-]?\s*(\d[\d\s\u00a0]*(?:[.,]\d+)?)\s*(?:EUR|€)",
    re.IGNORECASE,
)
_DATE_RE = re.compile(r"Date\s+du\s+devis\s*[:\-]?\s*(\d{4}\s*-\s*\d{2}\s*-\s*\d{2})", re.IGNORECASE)
_REF_RE = re.compile(r"R[eé]f[eé]rence\s*[:\-]?\s*([A-Za-z0-9-]+)", re.IGNORECASE)
_ZONE_RE = re.compile(r"Zone\s*[:\-]?\s*(.+)", re.IGNORECASE)

_MIN_NATIVE_TEXT_CHARS = 20
_OCR_DPI = 200


class DocumentExtractionError(VeriClaimValidationError):
    """Raised when a repair estimate document cannot be read or parsed."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(ErrorCode.EXTRACTION_FAILED, message, details)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "document"


def _parse_amount(raw: str) -> float:
    normalized = re.sub(r"[\s\u00a0]+", "", raw).replace(",", ".")
    return float(normalized)


@lru_cache(maxsize=1)
def _get_ocr_engine() -> RapidOCR:
    """Lazily initialize and cache the local RapidOCR ONNX engine."""
    try:
        return RapidOCR()
    except Exception as exc:
        raise DocumentExtractionError(
            f"Unable to initialize local RapidOCR engine: {exc}",
            details={"reason": "ocr_unavailable", "error": type(exc).__name__},
        ) from exc


def _ocr_pdf_page(page: pymupdf.Page, page_number: int, path: Path) -> str:
    """Render a PDF page to PNG bytes and extract text locally with RapidOCR."""
    try:
        image_bytes = page.get_pixmap(dpi=_OCR_DPI).tobytes("png")
        ocr_engine = _get_ocr_engine()
        result, _ = ocr_engine(image_bytes)
    except DocumentExtractionError:
        raise
    except Exception as exc:
        raise DocumentExtractionError(
            f"OCR failed on page {page_number} of {path.name}: {exc}",
            details={
                "path": str(path),
                "page": page_number,
                "reason": "ocr_failed",
                "error": type(exc).__name__,
            },
        ) from exc

    lines = [
        str(entry[1]).strip()
        for entry in (result or [])
        if entry and len(entry) >= 2 and entry[1] and str(entry[1]).strip()
    ]
    return "\n".join(lines)


def _format_page_ref(filename: str, pages: list[int]) -> str:
    if len(pages) == 1:
        return f"{filename}#page={pages[0]}"
    if pages == list(range(pages[0], pages[-1] + 1)):
        return f"{filename}#pages={pages[0]}-{pages[-1]}"
    return f"{filename}#pages={','.join(str(p) for p in pages)}"


def _read_text_document(path: Path) -> str:
    try:
        content = path.read_text(encoding="utf-8").strip()
    except (UnicodeDecodeError, OSError) as exc:
        raise DocumentExtractionError(
            f"Unable to read or decode document {path.name}: {exc}",
            details={"path": str(path), "error": type(exc).__name__},
        ) from exc

    if not content:
        raise DocumentExtractionError(
            f"Repair estimate document is empty: {path.name}",
            details={"path": str(path), "reason": "empty_document"},
        )
    return content


def _extract_pdf(path: Path) -> tuple[str, int, list[int], list[int], str]:
    try:
        doc = pymupdf.open(path)
    except (pymupdf.FileDataError, RuntimeError, OSError) as exc:
        raise DocumentExtractionError(
            f"Unable to open PDF document {path.name}: {exc}",
            details={"path": str(path), "error": type(exc).__name__},
        ) from exc

    with doc:
        if doc.needs_pass:
            raise DocumentExtractionError(
                f"PDF document is password-protected: {path.name}",
                details={"path": str(path), "reason": "password_protected"},
            )

        page_count = doc.page_count
        if page_count == 0:
            raise DocumentExtractionError(
                f"PDF document has no pages: {path.name}",
                details={"path": str(path), "reason": "empty_pdf"},
            )

        page_texts: list[str] = []
        pages_extracted: list[int] = []
        pages_ocred: list[int] = []
        for page_number, page in enumerate(doc, start=1):
            try:
                native_text = page.get_text("text").strip()
            except (RuntimeError, ValueError) as exc:
                raise DocumentExtractionError(
                    f"Failed to extract text from page {page_number} of {path.name}: {exc}",
                    details={"path": str(path), "page": page_number, "error": type(exc).__name__},
                ) from exc

            if len(native_text) >= _MIN_NATIVE_TEXT_CHARS:
                page_texts.append(native_text)
                pages_extracted.append(page_number)
                continue

            ocr_text = _ocr_pdf_page(page, page_number, path)
            if ocr_text:
                page_texts.append(ocr_text)
                pages_extracted.append(page_number)
                pages_ocred.append(page_number)
            elif native_text:
                page_texts.append(native_text)
                pages_extracted.append(page_number)

        if not page_texts:
            raise DocumentExtractionError(
                f"PDF document contains no extractable text: {path.name}",
                details={"path": str(path), "reason": "no_extractable_text", "page_count": page_count},
            )

        if not pages_ocred:
            extraction_method = "native_pdf"
        elif len(pages_ocred) == len(pages_extracted):
            extraction_method = "ocr_pdf"
        else:
            extraction_method = "hybrid_pdf"

        return "\n".join(page_texts), page_count, pages_extracted, pages_ocred, extraction_method


def analyze_document(path: Path) -> list[EvidenceItem]:
    """Parse a repair estimate document (TXT, MD, native PDF, or scanned PDF) into EvidenceItems."""
    if path.suffix.lower() == ".pdf":
        content, page_count, pages_extracted, pages_ocred, extraction_method = _extract_pdf(path)
        source_ref = _format_page_ref(path.name, pages_extracted)
        confidence = {"native_pdf": 0.99, "hybrid_pdf": 0.94, "ocr_pdf": 0.90}[extraction_method]
        extra_attributes: dict[str, Any] = {
            "extraction_method": extraction_method,
            "page_count": page_count,
            "pages_extracted": pages_extracted,
            "pages_ocred": pages_ocred,
        }
    else:
        content = _read_text_document(path)
        source_ref = f"{path.name}#Montant total TTC"
        confidence = 0.99
        extra_attributes = {"extraction_method": "text"}

    amount_match = _AMOUNT_RE.search(content)
    date_match = _DATE_RE.search(content)
    if not amount_match or not date_match:
        raise DocumentExtractionError(
            f"Could not extract required fields (amount/date) from {path.name}.",
            details={"path": str(path)},
        )

    amount_eur = _parse_amount(amount_match.group(1))
    estimate_date = re.sub(r"\s+", "", date_match.group(1))
    ref_match = _REF_RE.search(content)
    zone_match = _ZONE_RE.search(content)
    reference = ref_match.group(1).strip() if ref_match else "UNKNOWN"
    zone = zone_match.group(1).strip() if zone_match else "non specifiee"

    return [
        EvidenceItem(
            evidence_id=f"ev-pdf-{_slugify(path.stem)}",
            source_type="pdf",
            source_ref=source_ref,
            claim=(
                f"Le devis de reparation ({reference}) indique un montant de "
                f"{amount_eur:.0f} EUR TTC date du {estimate_date}."
            ),
            confidence=confidence,
            attributes={
                "amount_eur": amount_eur,
                "estimate_date": estimate_date,
                "reference": reference,
                "zone": zone,
                **extra_attributes,
            },
        )
    ]

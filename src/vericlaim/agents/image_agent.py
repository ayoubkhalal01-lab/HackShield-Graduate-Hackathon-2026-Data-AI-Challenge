"""Image specialist agent inspecting SVG illustrations and raster damage photos."""

from datetime import datetime
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError

from vericlaim.schemas import ErrorCode, EvidenceItem
from vericlaim.validation import VeriClaimValidationError

_MIN_IMAGE_DIMENSION = 64
_MIN_CONTRAST_STD = 1.0
_BLUR_THRESHOLD = 100.0
_EXIF_DATE_RE = re.compile(r"^\s*(\d{4})[:\-](\d{2})[:\-](\d{2})")


class ImageQualityError(VeriClaimValidationError):
    """Raised when an image attachment is empty, corrupted, or unreadable."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(ErrorCode.LOW_QUALITY, message, details)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "image"


def _clean_exif_str(value: Any) -> str | None:
    if value is None:
        return None
    text = value.decode("utf-8", errors="ignore") if isinstance(value, bytes) else str(value)
    cleaned = text.replace("\x00", "").strip()
    return cleaned or None


def _normalize_exif_date(raw_dt: str | None) -> str | None:
    if not raw_dt:
        return None
    match = _EXIF_DATE_RE.match(raw_dt)
    if not match:
        return None
    candidate = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    try:
        datetime.strptime(candidate, "%Y-%m-%d")
    except ValueError:
        return None
    return candidate


def _extract_exif_metadata(raw_img: Image.Image) -> dict[str, Any]:
    """Safely extract non-sensitive EXIF traceability metadata without GPS coordinates."""
    metadata: dict[str, Any] = {
        "exif_date": None,
        "exif_datetime_original": None,
        "exif_datetime": None,
        "camera_make": None,
        "camera_model": None,
        "software": None,
        "has_gps": False,
    }
    try:
        exif = raw_img.getexif()
        if not exif:
            return metadata

        try:
            exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        except Exception:
            exif_ifd = {}

        dt_orig = _clean_exif_str(
            exif_ifd.get(ExifTags.Base.DateTimeOriginal)
            or exif.get(ExifTags.Base.DateTimeOriginal)
        )
        dt_mod = _clean_exif_str(exif.get(ExifTags.Base.DateTime))

        metadata["exif_datetime_original"] = dt_orig
        metadata["exif_datetime"] = dt_mod
        metadata["exif_date"] = _normalize_exif_date(dt_orig) or _normalize_exif_date(dt_mod)
        metadata["camera_make"] = _clean_exif_str(exif.get(ExifTags.Base.Make))
        metadata["camera_model"] = _clean_exif_str(exif.get(ExifTags.Base.Model))
        metadata["software"] = _clean_exif_str(exif.get(ExifTags.Base.Software))

        try:
            gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
            metadata["has_gps"] = isinstance(gps_ifd, dict) and len(gps_ifd) > 0
        except Exception:
            metadata["has_gps"] = False
    except Exception:
        return metadata
    return metadata


def _analyze_raster_image(path: Path) -> list[EvidenceItem]:
    """Decode and quality-check a raster image (PNG, JPG, JPEG, WEBP)."""
    try:
        with Image.open(path) as raw_img:
            raw_img.load()
            color_mode = raw_img.mode
            exif_metadata = _extract_exif_metadata(raw_img)
            try:
                img = ImageOps.exif_transpose(raw_img)
            except Exception:
                img = raw_img
            width, height = img.size
            gray_array = np.asarray(img.convert("L"), dtype=np.uint8)
    except Image.DecompressionBombError as exc:
        raise ImageQualityError(
            f"Image exceeds safe pixel limit (decompression bomb): {path.name}",
            details={"path": str(path), "reason": "decompression_bomb", "error": type(exc).__name__},
        ) from exc
    except (UnidentifiedImageError, EOFError, OSError, SyntaxError, ValueError) as exc:
        raise ImageQualityError(
            f"Corrupted or unreadable raster image: {path.name}",
            details={"path": str(path), "reason": "corrupted_image", "error": type(exc).__name__},
        ) from exc

    if width < _MIN_IMAGE_DIMENSION or height < _MIN_IMAGE_DIMENSION:
        raise ImageQualityError(
            f"Image resolution too small ({width}x{height}) for {path.name}.",
            details={
                "path": str(path),
                "reason": "too_small",
                "width": width,
                "height": height,
                "min_dimension": _MIN_IMAGE_DIMENSION,
            },
        )

    contrast_std = float(np.std(gray_array))
    if contrast_std < _MIN_CONTRAST_STD:
        raise ImageQualityError(
            f"Image is uniform or blank: {path.name}",
            details={
                "path": str(path),
                "reason": "uniform_image",
                "contrast_std": round(contrast_std, 4),
            },
        )

    try:
        blur_score = round(float(cv2.Laplacian(gray_array, cv2.CV_64F).var()), 2)
        edges = cv2.Canny(gray_array, 100, 200)
        edge_density = round(float(np.count_nonzero(edges)) / float(edges.size), 4)
    except cv2.error as exc:
        raise ImageQualityError(
            f"OpenCV image analysis failed for {path.name}: {exc}",
            details={"path": str(path), "reason": "opencv_error", "error": type(exc).__name__},
        ) from exc
    brightness_mean = round(float(np.mean(gray_array)), 2)
    is_blurry = blur_score < _BLUR_THRESHOLD
    img_format = path.suffix.lower().lstrip(".")

    attributes: dict[str, Any] = {
        "width": width,
        "height": height,
        "format": img_format,
        "color_mode": color_mode,
        "blur_score": blur_score,
        "is_blurry": is_blurry,
        "brightness_mean": brightness_mean,
        "contrast_std": round(contrast_std, 2),
        "edge_density": edge_density,
        **exif_metadata,
        "severity": "unknown",
        "damage_detection_status": "not_evaluated",
    }
    if is_blurry:
        attributes["quality_warning"] = "blurry"
        claim = (
            f"Image raster ({path.name}, {width}x{height}) decodee mais floue "
            f"(blur_score={blur_score})."
        )
        confidence = 0.55
    else:
        claim = (
            f"Image raster fournie ({path.name}, {width}x{height}, {img_format.upper()}) "
            f"prete pour inspection visuelle."
        )
        confidence = 0.75

    return [
        EvidenceItem(
            evidence_id=f"ev-image-{_slugify(path.stem)}",
            source_type="image",
            source_ref=path.name,
            claim=claim,
            confidence=confidence,
            attributes=attributes,
        )
    ]


def analyze_image(path: Path) -> list[EvidenceItem]:
    """Analyze an SVG or raster damage image and emit a structured EvidenceItem."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ImageQualityError(
            f"Unable to access image file {path.name}: {exc}",
            details={"path": str(path), "error": type(exc).__name__},
        ) from exc

    if size == 0:
        raise ImageQualityError(f"Image file is empty: {path.name}", details={"path": str(path)})

    if path.suffix.lower() != ".svg":
        return _analyze_raster_image(path)

    try:
        root = ET.fromstring(path.read_text(encoding="utf-8"))
    except (ET.ParseError, UnicodeDecodeError, OSError) as exc:
        raise ImageQualityError(
            f"Corrupted or unreadable SVG image: {path.name}",
            details={"path": str(path), "error": type(exc).__name__},
        ) from exc

    texts = [el.text.strip() for el in root.iter() if el.text and el.text.strip()]
    joined = " ".join(texts)
    joined_lower = joined.lower()

    has_red_highlight = "#dc4b4b" in ET.tostring(root, encoding="unicode").lower()
    no_damage = "sans dommage" in joined_lower or "aucun dommage" in joined_lower

    if no_damage and not has_red_highlight:
        severity = "none"
    elif has_red_highlight:
        severity = "moderate"
    else:
        severity = "unknown"

    zone = "non specifiee"
    for t in texts:
        if "zone" in t.lower() and ":" in t:
            zone = t.split(":", 1)[1].strip()
            break

    evidence_id = f"ev-image-{_slugify(path.stem)}"
    summary = joined if joined else f"Illustration {path.name}"
    return [
        EvidenceItem(
            evidence_id=evidence_id,
            source_type="image",
            source_ref=f"{path.name}#svg",
            claim=f"Analyse visuelle de {path.name} : {summary}.",
            confidence=0.9 if severity != "unknown" else 0.7,
            attributes={"zone": zone, "severity": severity, "has_damage_marker": has_red_highlight},
        )
    ]

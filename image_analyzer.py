"""
Image Validation, Security, Metadata Inspection & Technical Integrity Analyzer.

Provides secure file upload handling (magic-header & full Pillow + OpenCV decode
validation, size caps, randomized filenames) and honest technical image checks
(dimensions, EXIF/PNG metadata inspection, SHA-256 & perceptual dHash, OpenCV
sharpness/brightness metrics, JPEG ELA indicator, and optional local provenance
lookup).

IMPORTANT: Technical checks and metadata absence do NOT prove factual
authenticity or image manipulation. Missing reliable evidence is reported
honestly as Insufficient evidence / Uncertain.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib
import io
import json
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageChops, ImageOps

ALLOWED_PIL_FORMATS = {
    "JPEG": "jpg",
    "PNG": "png",
    "WEBP": "webp",
}
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB
MIN_IMAGE_DIMENSION = 32
MAX_IMAGE_PIXELS = 25_000_000

EDITING_SOFTWARE_MARKERS = (
    "photoshop",
    "gimp",
    "canva",
    "lightroom",
    "picsart",
    "snapseed",
    "corel",
    "illustrator",
    "affinity",
    "pixelmator",
    "stable diffusion",
    "midjourney",
    "dall-e",
    "firefly",
    "comfyui",
    "automatic1111",
)

DESCRIPTIVE_METADATA_KEYS = (
    "ImageDescription",
    "UserComment",
    "XPTitle",
    "XPSubject",
    "XPKeywords",
    "XPComment",
    "Description",
    "Comment",
    "Title",
    "Caption",
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PROVENANCE_PATH = BASE_DIR / "model" / "known_provenance.json"


def validate_and_save_image(file_storage: Any, upload_dir: Path) -> tuple[bool, dict[str, Any], str]:
    """
    Validate an uploaded image strictly by reading bytes, checking size,
    verifying actual image decoding with Pillow and OpenCV (ignoring client
    filename/extension trust), and storing under a randomized UUID filename.

    Returns (success, info_dict, error_message).
    """
    if file_storage is None or not getattr(file_storage, "filename", ""):
        return False, {}, "Please select an image file to upload."

    original_name = os.path.basename(str(file_storage.filename)).strip()
    ext_part = original_name.rsplit(".", 1)[-1].lower() if "." in original_name else ""
    if ext_part and ext_part not in ALLOWED_EXTENSIONS:
        return (
            False,
            {},
            "Unsupported file extension. Allowed formats are JPG, JPEG, PNG, and WEBP.",
        )

    stream = file_storage.stream
    stream.seek(0)
    raw_bytes = stream.read(MAX_IMAGE_BYTES + 1)
    if not raw_bytes:
        return False, {}, "Uploaded image file is empty."

    if len(raw_bytes) > MAX_IMAGE_BYTES:
        return (
            False,
            {},
            f"Image file exceeds the maximum allowed size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB.",
        )

    # Verify image structure & prevent decompression bombs via Pillow
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_verify:
            detected_format = (img_verify.format or "").upper()
            width, height = img_verify.size
            if detected_format not in ALLOWED_PIL_FORMATS:
                return (
                    False,
                    {},
                    "Invalid image content. Only genuine JPG, PNG, and WEBP images are accepted.",
                )
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                return (
                    False,
                    {},
                    f"Image dimensions ({width}x{height}) are too small. Minimum is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} pixels.",
                )
            if width * height > MAX_IMAGE_PIXELS:
                return False, {}, "Image resolution exceeds the maximum safe pixel limit."
            img_verify.verify()
    except Exception:
        return False, {}, "Uploaded file could not be decoded as a valid image."

    # Secondary decode check using OpenCV to ensure full pixel decoding
    np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    cv_img = cv2.imdecode(np_buf, cv2.IMREAD_UNCHANGED)
    if cv_img is None or cv_img.size == 0:
        return False, {}, "Image pixel data appears corrupted or unreadable."

    upload_dir.mkdir(parents=True, exist_ok=True)
    canonical_ext = ALLOWED_PIL_FORMATS[detected_format]
    stored_filename = f"{uuid.uuid4().hex}.{canonical_ext}"
    target_path = (upload_dir / stored_filename).resolve()

    if target_path.parent != upload_dir.resolve():
        return False, {}, "Invalid upload destination path."

    target_path.write_bytes(raw_bytes)
    return (
        True,
        {
            "stored_filename": stored_filename,
            "file_path": str(target_path),
            "detected_format": detected_format,
            "file_size_bytes": len(raw_bytes),
        },
        "",
    )


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit perceptual difference hash (dHash) as a hex string."""
    gray = ImageOps.grayscale(image).resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:016x}"


def _decode_exif_value(value: Any) -> str:
    """Safely convert EXIF tag values (including UTF-16LE XP* bytes) to readable strings."""
    if isinstance(value, bytes):
        for encoding in ("utf-16le", "utf-8", "latin-1"):
            try:
                decoded = value.decode(encoding, errors="ignore").replace("\x00", "").strip()
                if decoded:
                    return decoded
            except Exception:
                continue
        return ""
    return str(value).replace("\x00", "").strip()


def extract_image_metadata(image: Image.Image) -> dict[str, str]:
    """Extract readable EXIF and PNG text metadata without failing on missing tags."""
    metadata: dict[str, str] = {}

    try:
        exif = image.getexif()
        if exif:
            for tag_id, raw_val in exif.items():
                tag_name = str(ExifTags.TAGS.get(tag_id, tag_id))
                cleaned = _decode_exif_value(raw_val)
                if cleaned and len(cleaned) <= 500:
                    metadata[tag_name] = cleaned
    except Exception:
        pass

    # Also read PNG textual info chunks if present
    for key, raw_val in getattr(image, "info", {}).items():
        if isinstance(raw_val, (str, bytes)) and key.lower() not in {"icc_profile", "exif"}:
            cleaned = _decode_exif_value(raw_val)
            if cleaned and len(cleaned) <= 500:
                metadata[str(key)] = cleaned

    return metadata


def compute_jpeg_ela_stats(image: Image.Image, quality: int = 90) -> dict[str, float] | None:
    """
    Compute exploratory Error Level Analysis (ELA) statistics for JPEG images.
    Note: ELA differences alone do NOT prove manipulation; re-saving on social
    media naturally alters compression residuals.
    """
    if (image.format or "").upper() != "JPEG":
        return None

    rgb_image = image.convert("RGB")
    buf = io.BytesIO()
    rgb_image.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as resaved:
        diff_img = ImageChops.difference(rgb_image, resaved)
        diff_arr = np.asarray(diff_img, dtype=np.float32)

    mean_diff = float(np.mean(diff_arr))
    max_diff = float(np.max(diff_arr))
    high_diff_ratio = float(np.mean(np.max(diff_arr, axis=2) > 35.0))
    return {
        "mean_diff": round(mean_diff, 2),
        "max_diff": round(max_diff, 2),
        "high_diff_ratio": round(high_diff_ratio, 4),
    }


def check_local_provenance(
    sha256_hash: str,
    dhash_value: str,
    provenance_path: Path = DEFAULT_PROVENANCE_PATH,
) -> dict[str, Any]:
    """
    Check image hashes against an optional local provenance JSON registry.
    Never invents external reverse-image search matches.
    """
    if not provenance_path.is_file():
        return {
            "checked": True,
            "matched": False,
            "status": "No local provenance match (no external reverse-image search API connected).",
            "record": None,
        }

    try:
        entries = json.loads(provenance_path.read_text(encoding="utf-8"))
        if isinstance(entries, list):
            for entry in entries:
                if entry.get("sha256") == sha256_hash or entry.get("dhash") == dhash_value:
                    return {
                        "checked": True,
                        "matched": True,
                        "status": f"Matched local provenance registry entry: {entry.get('source', 'Verified Reference')}.",
                        "record": entry,
                    }
    except Exception:
        return {
            "checked": False,
            "matched": False,
            "status": "Local provenance registry could not be read.",
            "record": None,
        }

    return {
        "checked": True,
        "matched": False,
        "status": "No matching entry found in local provenance registry.",
        "record": None,
    }


def analyze_image(
    image_path: str | Path,
    provenance_path: Path = DEFAULT_PROVENANCE_PATH,
) -> dict[str, Any]:
    """
    Perform technical image validation, metadata inspection, OpenCV integrity
    metrics, perceptual & cryptographic hashing, and honest provenance reporting.
    """
    path = Path(image_path)
    raw_bytes = path.read_bytes()
    sha256_hash = hashlib.sha256(raw_bytes).hexdigest()
    file_size_kb = round(len(raw_bytes) / 1024.0, 2)

    with Image.open(path) as img:
        img_format = (img.format or path.suffix.lstrip(".")).upper()
        width, height = img.size
        mode = img.mode
        dhash_value = compute_dhash(img)
        metadata = extract_image_metadata(img)
        ela_stats = compute_jpeg_ela_stats(img)

    # OpenCV technical quality indicators
    cv_bgr = cv2.imread(str(path))
    if cv_bgr is None:
        raise ValueError("OpenCV failed to decode the stored image.")
    gray = cv2.cvtColor(cv_bgr, cv2.COLOR_BGR2GRAY)
    sharpness_score = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
    brightness_mean = round(float(np.mean(gray)), 2)
    contrast_std = round(float(np.std(gray)), 2)

    # Inspect metadata for editing/AI generation tools & descriptive captions
    software_raw = metadata.get("Software", "")
    all_meta_text = " ".join(f"{k}: {v}" for k, v in metadata.items()).lower()
    detected_editing_tools = [
        tool for tool in EDITING_SOFTWARE_MARKERS if tool in all_meta_text
    ]

    camera_info = " ".join(
        part for part in (metadata.get("Make", ""), metadata.get("Model", "")) if part
    ).strip()
    capture_date = metadata.get("DateTimeOriginal") or metadata.get("DateTime") or ""

    descriptive_texts = [
        metadata[k] for k in DESCRIPTIVE_METADATA_KEYS if k in metadata and metadata[k]
    ]
    embedded_caption = " ".join(descriptive_texts).strip()

    provenance = check_local_provenance(
        sha256_hash=sha256_hash,
        dhash_value=dhash_value,
        provenance_path=provenance_path,
    )

    checks_performed = [
        f"File & pixel decoding validation ({img_format}, {width}x{height}px, mode {mode})",
        f"Cryptographic SHA-256 & perceptual dHash calculation ({dhash_value})",
        "EXIF / PNG metadata tag inspection (camera, capture timestamp, software markers)",
        f"OpenCV visual quality metrics (sharpness={sharpness_score}, contrast={contrast_std})",
        "Local provenance hash check (no trained deepfake/tampering model loaded)",
    ]
    if ela_stats is not None:
        checks_performed.append(
            f"Exploratory JPEG Error Level Analysis (mean diff={ela_stats['mean_diff']}, max diff={ela_stats['max_diff']})"
        )

    findings: list[str] = []
    if detected_editing_tools:
        findings.append(
            f"Editing or generation software tag detected in metadata: {', '.join(detected_editing_tools)}."
        )
    if camera_info:
        findings.append(f"Camera hardware metadata present: {camera_info}.")
    if capture_date:
        findings.append(f"Embedded capture timestamp: {capture_date}.")
    if not metadata:
        findings.append(
            "No EXIF or text metadata found. Note: messaging apps and social platforms routinely strip metadata; missing EXIF does not prove manipulation."
        )
    if ela_stats and ela_stats["high_diff_ratio"] > 0.08:
        findings.append(
            "Elevated JPEG recompression residual variance observed (can occur from heavy recompression or editing)."
        )

    # Honest calibrated assessment following strict evidence rules
    if provenance["matched"] and provenance["record"] and provenance["record"].get("label") == "manipulated":
        assessment = "Possible manipulation indicators detected"
        category = "red"
        summary = (
            "The uploaded image hash matches a known manipulated entry in the local provenance registry."
        )
    elif detected_editing_tools:
        assessment = "Possible manipulation indicators detected"
        category = "red"
        summary = (
            f"Embedded metadata references image editing or synthetic generation software "
            f"({', '.join(detected_editing_tools)}). Manual verification is recommended."
        )
    elif ela_stats and ela_stats["max_diff"] > 70.0 and ela_stats["high_diff_ratio"] > 0.12:
        assessment = "Uncertain"
        category = "yellow"
        summary = (
            "Elevated JPEG compression residuals were observed, which can occur either from "
            "re-saving/resizing or localized editing. Technical checks alone cannot confirm manipulation."
        )
    elif camera_info or capture_date or (
        provenance["matched"] and provenance["record"] and provenance["record"].get("label") == "authentic"
    ):
        assessment = "No manipulation evidence detected"
        category = "green"
        summary = (
            "File integrity passed and camera/capture metadata was present without editing-software tags. "
            "However, technical checks cannot verify whether the scene matches a given news claim."
        )
    else:
        assessment = "Insufficient evidence"
        category = "yellow"
        summary = (
            "The image decoded cleanly with no editing tags, but lacks verifiable camera EXIF or "
            "external provenance records. Technical inspection alone cannot determine authenticity."
        )

    return {
        "assessment": assessment,
        "category": category,
        "summary": summary,
        "format": img_format,
        "dimensions": f"{width} x {height} px",
        "width": width,
        "height": height,
        "aspect_ratio": round(width / height, 2),
        "mode": mode,
        "file_size_kb": file_size_kb,
        "sha256": sha256_hash,
        "dhash": dhash_value,
        "metadata": metadata,
        "metadata_count": len(metadata),
        "software": software_raw or "Not present",
        "camera_info": camera_info or "Not present",
        "capture_date": capture_date or "Not present",
        "embedded_caption": embedded_caption,
        "detected_editing_tools": detected_editing_tools,
        "sharpness_score": sharpness_score,
        "brightness_mean": brightness_mean,
        "contrast_std": contrast_std,
        "ela_stats": ela_stats,
        "provenance": provenance,
        "checks_performed": checks_performed,
        "findings": findings,
        "limitations_note": (
            "Image analysis is currently limited to technical file validation, metadata inspection, "
            "perceptual hashing, and OpenCV signal checks. No trained deepfake or tampering dataset "
            "model is loaded, and missing EXIF metadata never proves manipulation."
        ),
    }

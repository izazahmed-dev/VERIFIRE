"""Local screenshot OCR wrapper with deterministic fallback for VERIFIRE.

Zero external LLM/OCR API calls and zero external model weight downloads.
Uses `pytesseract` only if both the package and a local `tesseract` binary on PATH
are available, or preinstalled `rapidocr_onnxruntime` with local bundled weights.
Otherwise validates the upload with Pillow + OpenCV, inspects PNG tEXt/iTXt/zTXt
chunks, and returns a clean fallback response.
"""

from __future__ import annotations

import importlib.util
import io
import shutil
import struct
import zlib
from typing import Any

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:
    cv2 = None  # Optional in slim serverless deployments (Pillow handles validation)
import numpy as np
from fastapi import HTTPException
try:
    from PIL import Image, UnidentifiedImageError  # type: ignore[import-not-found]
except ImportError:
    Image = None  # type: ignore[assignment]
    UnidentifiedImageError = OSError  # type: ignore[assignment,misc]

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_FORMATS = {"PNG", "JPEG", "JPG", "WEBP", "BMP", "TIFF"}

_IGNORED_PNG_TEXT_KEYS = {
    "software",
    "creation time",
    "xml:com.adobe.xmp",
    "icc_profile",
}


def get_ocr_status() -> tuple[bool, str]:
    """Check whether a strictly local OCR engine is available without downloading weights."""
    if importlib.util.find_spec("pytesseract") is not None and shutil.which("tesseract"):
        return True, "pytesseract"

    rapid_spec = importlib.util.find_spec("rapidocr_onnxruntime")
    if rapid_spec is not None and rapid_spec.submodule_search_locations:
        # Only enable rapidocr_onnxruntime if bundled local .onnx weights already exist on disk
        from pathlib import Path

        for root in rapid_spec.submodule_search_locations:
            if any(Path(root).rglob("*.onnx")):
                return True, "rapidocr_onnxruntime"

    return False, "unavailable_fallback"


def _extract_png_text_chunks(raw_bytes: bytes) -> str:
    """Parse PNG tEXt, iTXt, and zTXt chunks deterministically from raw PNG bytes."""
    if not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return ""

    pos = 8
    chunks: list[str] = []
    total_len = len(raw_bytes)

    while pos + 8 <= total_len:
        length = struct.unpack(">I", raw_bytes[pos : pos + 4])[0]
        chunk_type = raw_bytes[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > total_len:
            break
        data = raw_bytes[data_start:data_end]
        pos = data_end + 4

        if chunk_type == b"tEXt":
            if b"\x00" in data:
                key_b, val_b = data.split(b"\x00", 1)
                key = key_b.decode("latin-1", errors="replace").strip().lower()
                val = val_b.decode("utf-8", errors="replace").strip()
                if val and key not in _IGNORED_PNG_TEXT_KEYS:
                    chunks.append(val)
        elif chunk_type == b"zTXt":
            if b"\x00" in data:
                key_b, rest = data.split(b"\x00", 1)
                key = key_b.decode("latin-1", errors="replace").strip().lower()
                if len(rest) >= 2 and rest[0] == 0:
                    try:
                        val = zlib.decompress(rest[1:]).decode("utf-8", errors="replace").strip()
                    except zlib.error:
                        val = ""
                    if val and key not in _IGNORED_PNG_TEXT_KEYS:
                        chunks.append(val)
        elif chunk_type == b"iTXt":
            parts = data.split(b"\x00", 5)
            if len(parts) == 6:
                key = parts[0].decode("utf-8", errors="replace").strip().lower()
                comp_flag = parts[1][:1]
                text_bytes = parts[5]
                if comp_flag == b"\x01":
                    try:
                        val = zlib.decompress(text_bytes).decode("utf-8", errors="replace").strip()
                    except zlib.error:
                        val = ""
                else:
                    val = text_bytes.decode("utf-8", errors="replace").strip()
                if val and key not in _IGNORED_PNG_TEXT_KEYS:
                    chunks.append(val)
        elif chunk_type == b"IEND":
            break

    return "\n".join(chunks).strip()


def _inspect_opencv_stats(raw_bytes: bytes) -> tuple[int, int, float]:
    """Decode image via OpenCV when available to confirm pixel integrity."""
    if cv2 is None:
        return 0, 0, 0.0
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    mat = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if mat is None or mat.size == 0:
        return 0, 0, 0.0
    height, width = mat.shape[:2]
    mean_luma = float(np.mean(mat))
    return int(width), int(height), mean_luma


def _inspect_header_without_pil(raw_bytes: bytes, filename: str) -> tuple[str, int, int]:
    """Validate image magic bytes and dimensions without Pillow."""
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n") and len(raw_bytes) >= 24 and raw_bytes[12:16] == b"IHDR":
        width, height = struct.unpack(">II", raw_bytes[16:24])
        return "PNG", int(width), int(height)
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "JPEG", 0, 0
    if raw_bytes.startswith(b"RIFF") and len(raw_bytes) >= 12 and raw_bytes[8:12] == b"WEBP":
        return "WEBP", 0, 0
    if raw_bytes.startswith(b"BM") and len(raw_bytes) >= 26:
        width, height = struct.unpack("<ii", raw_bytes[18:26])
        return "BMP", abs(int(width)), abs(int(height))
    if raw_bytes.startswith((b"II*\x00", b"MM\x00*")):
        return "TIFF", 0, 0
    raise HTTPException(
        status_code=400,
        detail=f"Invalid or corrupt image file ({filename or 'upload'}): unrecognized header.",
    )


def extract_text_from_image_bytes(raw_bytes: bytes, filename: str = "") -> dict[str, Any]:
    """Validate uploaded image bytes and run local OCR or deterministic fallback."""
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded image exceeds 10 MB limit ({len(raw_bytes)} bytes).",
        )
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    rgb_img: Any = None
    if Image is not None:
        # Step 1: Strict Pillow decode + verify
        try:
            with Image.open(io.BytesIO(raw_bytes)) as verify_img:
                img_format = (verify_img.format or "UNKNOWN").upper()
                verify_img.verify()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid or corrupt image file ({filename or 'upload'}): {exc}",
            ) from exc

        if img_format not in ALLOWED_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image format '{img_format}'. Expected PNG, JPEG, or WebP.",
            )

        # Step 2: Reopen to read dimensions and convert for OCR
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                width, height = img.size
                rgb_img = img.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to decode image pixel stream ({filename or 'upload'}): {exc}",
            ) from exc
    else:
        img_format, width, height = _inspect_header_without_pil(raw_bytes, filename)

    # Step 3: OpenCV pixel validation & PNG embedded text chunk inspection
    cv_w, cv_h, _ = _inspect_opencv_stats(raw_bytes)
    if cv_w > 0 and cv_h > 0:
        width = cv_w
        height = cv_h
    png_chunk_text = _extract_png_text_chunks(raw_bytes) if img_format == "PNG" else ""

    ocr_available, ocr_engine = get_ocr_status()
    extracted_text = ""
    warning: str | None = None

    if ocr_available and ocr_engine == "pytesseract":
        import pytesseract  # type: ignore[import-not-found]

        extracted_text = pytesseract.image_to_string(rgb_img).strip()
        if not extracted_text and png_chunk_text:
            extracted_text = png_chunk_text
        if not extracted_text:
            warning = (
                "Local Tesseract OCR processed the image but detected no readable text. "
                "Paste the posting text directly or provide title/description metadata."
            )
    elif ocr_available and ocr_engine == "rapidocr_onnxruntime":
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

        engine = RapidOCR()
        ocr_result, _ = engine(np.array(rgb_img))
        if ocr_result:
            extracted_text = "\n".join(str(line[1]).strip() for line in ocr_result if len(line) >= 2).strip()
        if not extracted_text and png_chunk_text:
            extracted_text = png_chunk_text
        if not extracted_text:
            warning = (
                "Local RapidOCR processed the image but detected no readable text. "
                "Paste the posting text directly or provide title/description metadata."
            )
    else:
        extracted_text = png_chunk_text
        if extracted_text:
            warning = (
                "Local OCR binary (tesseract) is unavailable; extracted embedded PNG text metadata "
                "using deterministic local inspection instead."
            )
        else:
            warning = (
                "Local OCR binary (tesseract) is not installed on PATH and external cloud OCR/LLM APIs "
                "are disabled by policy. Image metadata was verified locally; paste posting text or "
                "metadata fields to run fraud analysis."
            )

    return {
        "ocr_available": ocr_available,
        "ocr_engine": ocr_engine,
        "extracted_text": extracted_text,
        "image_info": {
            "format": "JPEG" if img_format == "JPG" else img_format,
            "width": int(width),
            "height": int(height),
        },
        "warning": warning,
    }

"""Pydantic models, JSON Schema validation, and base64 image utilities."""

from __future__ import annotations

import base64
import io
import json
import re
from functools import lru_cache
from typing import Any, Dict, List, Literal, Tuple

import jsonschema
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import IMAGE_MAX_DIM, SCHEMAS_DIR

DATA_URL_RE = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,", re.IGNORECASE)
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}


class AssistRequest(BaseModel):
    """Strict mirror of schemas/assist_request.schema.json."""

    model_config = ConfigDict(extra="forbid")

    inquiry: str = Field(..., min_length=1)
    image_base64: str = Field(..., min_length=1)

    @field_validator("inquiry")
    @classmethod
    def inquiry_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("inquiry must not be blank or whitespace-only.")
        return stripped


class SourceItem(BaseModel):
    """Strict mirror of AssistResponse.sources[] item."""

    model_config = ConfigDict(extra="forbid")

    manual_id: str = Field(..., min_length=1)
    page: int = Field(..., ge=1)
    section: str = Field(..., min_length=1)
    excerpt: str = Field(..., min_length=1)


class AssistResponse(BaseModel):
    """Strict mirror of schemas/assist_response.schema.json."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "needs_clarification"]
    answer: str = Field(..., min_length=1)
    sources: List[SourceItem]


@lru_cache(maxsize=2)
def _load_schema(filename: str) -> Dict[str, Any]:
    path = SCHEMAS_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def validate_request_contract(payload: Dict[str, Any]) -> None:
    schema = _load_schema("assist_request.schema.json")
    jsonschema.validate(instance=payload, schema=schema)


def validate_response_contract(payload: Dict[str, Any]) -> None:
    schema = _load_schema("assist_response.schema.json")
    jsonschema.validate(instance=payload, schema=schema)
    if payload["status"] == "ok" and len(payload["sources"]) < 1:
        raise ValueError("Contract invariant violated: status='ok' requires at least one source.")
    if payload["status"] == "needs_clarification" and len(payload["sources"]) != 0:
        raise ValueError("Contract invariant violated: status='needs_clarification' requires sources=[].")


def decode_and_prepare_image(
    image_base64: str,
    max_dim: int = IMAGE_MAX_DIM,
) -> Tuple[str, Dict[str, Any]]:
    """Decode raw base64 or data URL, validate format, resize for VLM, return raw base64 JPEG/PNG + meta."""
    cleaned = image_base64.strip()
    is_data_url = bool(DATA_URL_RE.match(cleaned))
    if is_data_url:
        cleaned = DATA_URL_RE.sub("", cleaned, count=1)

    try:
        raw_bytes = base64.b64decode(cleaned, validate=True)
    except Exception as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
    except Exception as exc:
        raise ValueError(f"Could not decode image bytes: {exc}") from exc

    orig_format = (img.format or "").upper()
    if orig_format not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported image format '{orig_format}'. Expected one of {sorted(SUPPORTED_FORMATS)}."
        )

    orig_w, orig_h = img.size

    # Normalize orientation from EXIF if present
    try:
        from PIL import ImageOps

        img = ImageOps.exif_transpose(img)
    except Exception:
        pass

    if img.mode != "RGB":
        img = img.convert("RGB")

    # Resize down to max_dim preserving aspect ratio
    resized = False
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
        resized = True

    out_buf = io.BytesIO()
    img.save(out_buf, format="JPEG", quality=88, optimize=True)
    out_bytes = out_buf.getvalue()
    out_b64 = base64.b64encode(out_bytes).decode("ascii")

    meta = {
        "original_format": orig_format,
        "was_data_url": is_data_url,
        "original_size": [orig_w, orig_h],
        "processed_size": [img.size[0], img.size[1]],
        "resized": resized,
        "original_bytes": len(raw_bytes),
        "processed_bytes": len(out_bytes),
    }
    return out_b64, meta

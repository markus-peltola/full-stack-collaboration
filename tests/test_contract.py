"""Automated tests verifying strict JSON Schema contract, scoped retrieval, and citation invariants."""

from __future__ import annotations

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import app
from src.pipeline import _merge_refined_chunks, _renumber_citations_and_build_sources
from src.retrieval import LocalCorpusIndex
from src.schemas import (
    decode_and_prepare_image,
    validate_request_contract,
    validate_response_contract,
)


def _sample_image_b64(fmt: str = "PNG", data_url: bool = False) -> str:
    img = Image.new("RGB", (128, 96), color=(180, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    raw = base64.b64encode(buf.getvalue()).decode("ascii")
    if data_url:
        mime = "jpeg" if fmt.upper() == "JPEG" else fmt.lower()
        return f"data:image/{mime};base64,{raw}"
    return raw


def test_request_schema_valid_and_rejects_extra_fields():
    valid = {"inquiry": "It won't turn on.", "image_base64": _sample_image_b64()}
    validate_request_contract(valid)

    with pytest.raises(Exception):
        validate_request_contract({**valid, "extra_field": "not_allowed"})


def test_response_schema_validates_ok_and_clarification():
    ok_resp = {
        "status": "ok",
        "answer": "Check the power cord [1].",
        "sources": [
            {
                "manual_id": "kitchenaid-mixer",
                "page": 34,
                "section": "APPENDIX B: Troubleshooting Quick Reference Guide",
                "excerpt": "Check power cord for continuity using a multimeter.",
            }
        ],
    }
    validate_response_contract(ok_resp)

    clarify_resp = {
        "status": "needs_clarification",
        "answer": "Device not recognized. Please share a clearer photo.",
        "sources": [],
    }
    validate_response_contract(clarify_resp)

    # additionalProperties: false must reject extra keys
    with pytest.raises(Exception):
        validate_response_contract({**ok_resp, "trace_id": "forbidden"})

    # ok without sources must fail invariant
    with pytest.raises(ValueError):
        validate_response_contract({"status": "ok", "answer": "Try X.", "sources": []})


def test_decode_raw_base64_and_data_url_formats():
    for fmt in ("JPEG", "PNG", "WEBP"):
        for use_url in (False, True):
            payload = _sample_image_b64(fmt=fmt, data_url=use_url)
            b64_out, meta = decode_and_prepare_image(payload, max_dim=64)
            assert len(b64_out) > 20
            assert meta["original_format"] == fmt
            assert meta["was_data_url"] is use_url
            assert max(meta["processed_size"]) == 64


def test_citation_verifier_renumbers_and_strips_hallucinated_refs():
    chunks = [
        {"manual_id": "mac-mini-m1-2020", "page": 11, "section": "Electrical Safety", "text": "Wait 2 minutes."},
        {"manual_id": "mac-mini-m1-2020", "page": 27, "section": "Fan > Removal", "text": "Remove 4 T6 screws."},
    ]
    ans, sources, audit = _renumber_citations_and_build_sources(
        "Remove the four T6 screws [2] after waiting 2 minutes [1]. Ignore fake [9].",
        chunks,
    )
    assert "[1]" in ans and "[2]" in ans and "[9]" not in ans
    assert sources[0].page == 27  # [2] appeared first -> renumbered to [1]
    assert sources[1].page == 11  # [1] appeared second -> renumbered to [2]
    assert audit["invalid_citations_stripped"] == [9]

    # Hallucinated-only citations must be stripped even when fallback [1] is attached
    ans2, sources2, audit2 = _renumber_citations_and_build_sources(
        "Unplug the Mac mini first [99].",
        chunks,
    )
    assert "[99]" not in ans2 and "[1]" in ans2
    assert len(sources2) == 1 and sources2[0].page == 11
    assert audit2["invalid_citations_stripped"] == [99]
    assert audit2["fallback_attached"] is True


def test_agentic_merge_prioritizes_refined_chunks_when_insufficient():
    prior = [
        {"chunk_id": "old-1", "dense_score": 0.59, "rrf_score": 0.03},
        {"chunk_id": "old-2", "dense_score": 0.57, "rrf_score": 0.02},
        {"chunk_id": "old-3", "dense_score": 0.55, "rrf_score": 0.01},
    ]
    refined = [
        {"chunk_id": "new-speaker", "dense_score": 0.52, "rrf_score": 0.04},
        {"chunk_id": "new-speaker-2", "dense_score": 0.50, "rrf_score": 0.03},
    ]
    merged = _merge_refined_chunks(refined, prior, top_k=3, prioritize_refined=True)
    assert [c["chunk_id"] for c in merged] == ["new-speaker", "new-speaker-2", "old-1"]

    blended = _merge_refined_chunks(refined, prior, top_k=3, prioritize_refined=False)
    assert [c["chunk_id"] for c in blended] == ["old-1", "old-2", "old-3"]


def test_safety_chunks_cover_hardware_repair_manuals():
    idx = LocalCorpusIndex()
    idx.load()
    for mid in ("mac-mini-m1-2020", "kitchenaid-mixer", "xbox-series-x"):
        safety = idx.get_safety_chunk(mid)
        assert safety is not None, f"Expected safety chunk for {mid}"
        assert safety["manual_id"] == mid
        assert safety["injected_safety"] is True


def test_scoped_retrieval_never_leaks_other_manuals():
    idx = LocalCorpusIndex()
    idx.load()
    for mid in idx.manuals:
        hits = idx.retrieve_scoped(mid, "power cable fan battery safety warning", top_k=5)
        assert len(hits) >= 1
        assert all(h["manual_id"] == mid for h in hits)
        assert all(h["page"] >= 1 for h in hits)


def test_fastapi_endpoints_contract():
    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["index_loaded"] is True
        assert "llm_installed" in h_json["ollama"]

        m = client.get("/api/v1/manuals")
        assert m.status_code == 200
        manuals = m.json()["manuals"]
        assert len(manuals) >= 4

        # Extra property in request body must be rejected with 422
        bad = client.post(
            "/api/v1/assist",
            json={"inquiry": "test", "image_base64": _sample_image_b64(), "unexpected": 123},
        )
        assert bad.status_code == 422

        # Blank/whitespace-only inquiry must be rejected with 422
        blank = client.post(
            "/api/v1/assist",
            json={"inquiry": "   \n\t ", "image_base64": _sample_image_b64()},
        )
        assert blank.status_code == 422

        # Web UI served at root without stale browser caching
        ui = client.get("/")
        assert ui.status_code == 200
        assert "Multi-Device Repair Assistant" in ui.text
        assert "no-cache" in ui.headers.get("cache-control", "")

        js = client.get("/static/app.js")
        assert js.status_code == 200
        assert "no-cache" in js.headers.get("cache-control", "")
        assert "formatDuration" in js.text

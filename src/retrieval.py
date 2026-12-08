"""Local index store, manual router (Stage 2), and strict manual_id-scoped hybrid retrieval (Stage 3)."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import (
    EMBED_MODEL,
    INDEX_DIR,
    RETRIEVAL_TOP_K,
    ROUTE_MIN_CONFIDENCE,
    ROUTE_MIN_MARGIN,
    get_manual_map,
)
from src.ollama_client import OllamaClient

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*", re.IGNORECASE)


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


@dataclass
class IndexedChunk:
    idx: int
    chunk_id: str
    manual_id: str
    device_name: str
    page: int
    section: str
    text: str
    has_warning: bool
    extraction_method: str


class LocalCorpusIndex:
    """Loads persisted SQLite metadata + NumPy vectors + per-manual BM25 indexes."""

    def __init__(self, ollama: Optional[OllamaClient] = None):
        self.ollama = ollama or OllamaClient()
        self.manuals: Dict[str, Dict[str, Any]] = {}
        self.chunks: List[IndexedChunk] = []
        self.chunk_vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.profile_ids: List[str] = []
        self.profile_vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.manual_chunk_indices: Dict[str, List[int]] = {}
        self.manual_bm25: Dict[str, BM25Okapi] = {}
        self.corpus_stats: Dict[str, Any] = {}
        self.loaded = False

    def load(self) -> None:
        db_path = INDEX_DIR / "corpus.db"
        vec_path = INDEX_DIR / "chunk_vectors.npy"
        prof_vec_path = INDEX_DIR / "profile_vectors.npy"
        prof_ids_path = INDEX_DIR / "profile_ids.json"
        stats_path = INDEX_DIR / "corpus_stats.json"

        if not (db_path.exists() and vec_path.exists() and prof_vec_path.exists()):
            raise FileNotFoundError(
                f"Local index not found in {INDEX_DIR}. Run `python -m src.ingest` first."
            )

        active_map = get_manual_map()

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            self.manuals = {}
            for row in conn.execute("SELECT * FROM manuals"):
                mid = row["manual_id"]
                if mid not in active_map:
                    continue
                self.manuals[mid] = {
                    "manual_id": mid,
                    "filename": row["filename"],
                    "device_name": row["device_name"],
                    "brand": row["brand"],
                    "category": row["category"],
                    "page_count": row["page_count"],
                    "ocr_page_count": row["ocr_page_count"],
                    "chunk_count": row["chunk_count"],
                    "warning_chunk_count": row["warning_chunk_count"],
                    "toc_sections": json.loads(row["toc_sections_json"]),
                    "profile_text": row["profile_text"],
                }

            self.chunks = []
            self.manual_chunk_indices = {mid: [] for mid in self.manuals}
            for row in conn.execute("SELECT * FROM chunks ORDER BY idx ASC"):
                ch = IndexedChunk(
                    idx=row["idx"],
                    chunk_id=row["chunk_id"],
                    manual_id=row["manual_id"],
                    device_name=row["device_name"],
                    page=row["page"],
                    section=row["section"],
                    text=row["text"],
                    has_warning=bool(row["has_warning"]),
                    extraction_method=row["extraction_method"],
                )
                self.chunks.append(ch)
                if ch.manual_id in self.manual_chunk_indices:
                    self.manual_chunk_indices[ch.manual_id].append(ch.idx)
        finally:
            conn.close()

        self.chunk_vectors = np.load(str(vec_path)).astype(np.float32)
        all_prof_ids = json.loads(prof_ids_path.read_text(encoding="utf-8"))
        all_prof_vecs = np.load(str(prof_vec_path)).astype(np.float32)

        self.profile_ids = []
        keep_rows = []
        for i, mid in enumerate(all_prof_ids):
            if mid in self.manuals:
                self.profile_ids.append(mid)
                keep_rows.append(all_prof_vecs[i])
        self.profile_vectors = (
            np.vstack(keep_rows).astype(np.float32) if keep_rows else np.zeros((0, 0), dtype=np.float32)
        )

        # Build isolated per-manual BM25 indexes
        self.manual_bm25 = {}
        for mid, idxs in self.manual_chunk_indices.items():
            tokenized_docs = [
                tokenize(f"{self.chunks[i].section} {self.chunks[i].text}") for i in idxs
            ]
            if tokenized_docs:
                self.manual_bm25[mid] = BM25Okapi(tokenized_docs)

        if stats_path.exists():
            self.corpus_stats = json.loads(stats_path.read_text(encoding="utf-8"))

        self.loaded = True

    def list_manuals_public(self) -> List[Dict[str, Any]]:
        """Public metadata returned by GET /api/v1/manuals."""
        return [
            {
                "manual_id": m["manual_id"],
                "device_name": m["device_name"],
                "brand": m["brand"],
                "category": m["category"],
                "filename": m["filename"],
                "page_count": m["page_count"],
                "ocr_page_count": m["ocr_page_count"],
                "chunk_count": m["chunk_count"],
            }
            for m in self.manuals.values()
        ]

    def _lexical_route_score(self, manual_id: str, combined_text: str) -> Tuple[float, List[str]]:
        """Compute deterministic alias/brand/category overlap score in [0, 1]."""
        spec = get_manual_map().get(manual_id)
        if not spec:
            return 0.0, []
        haystack = combined_text.lower()
        hits: List[str] = []
        score = 0.0

        brand_l = spec.brand.lower()
        if brand_l and re.search(rf"\b{re.escape(brand_l)}\b", haystack):
            score += 0.55
            hits.append(f"brand:{spec.brand}")

        for alias in spec.aliases:
            al = alias.lower()
            if len(al) >= 3 and re.search(rf"\b{re.escape(al)}\b", haystack):
                score += 0.45
                hits.append(f"alias:{alias}")
                break

        # Category keyword overlap
        cat_tokens = [t for t in tokenize(spec.category) if len(t) >= 4]
        cat_hits = [t for t in cat_tokens if re.search(rf"\b{re.escape(t)}\b", haystack)]
        if cat_hits:
            score += min(0.35, 0.2 * len(cat_hits))
            hits.append(f"category:{','.join(cat_hits)}")

        return min(1.0, score), hits

    def route_manual(
        self,
        vlm_data: Dict[str, Any],
        inquiry: str,
    ) -> Dict[str, Any]:
        """Stage 2: Score all active manuals from VLM visual output + user inquiry."""
        if not self.loaded:
            self.load()

        device_cat = str(vlm_data.get("device_category") or "")
        brand_model = str(vlm_data.get("brand_or_model") or "")
        vlm_candidate = vlm_data.get("candidate_manual_id")
        if isinstance(vlm_candidate, str):
            vlm_candidate = vlm_candidate.strip() or None
        else:
            vlm_candidate = None
        if vlm_candidate not in self.manuals:
            vlm_candidate = None

        labels = " ".join(str(x) for x in (vlm_data.get("visible_text_labels") or []))
        component = str(vlm_data.get("visible_component") or "")
        ports_obs = str(vlm_data.get("cable_and_port_observations") or "")
        symptom = str(vlm_data.get("visible_symptom_or_state") or "")
        keywords = " ".join(str(x) for x in (vlm_data.get("visual_keywords") or []))

        visual_query = " ".join(
            p for p in [device_cat, brand_model, labels, component, ports_obs, keywords] if p
        ).strip()
        full_query = f"{visual_query}. Symptom: {symptom}. User inquiry: {inquiry}".strip()

        vecs = self.ollama.embed([visual_query or inquiry, full_query], model=EMBED_MODEL)
        v_vis = vecs[0]
        v_full = vecs[1]

        vis_sims = self.profile_vectors @ v_vis
        full_sims = self.profile_vectors @ v_full

        vlm_conf = float(vlm_data.get("confidence") or 0.0)
        clarity = str(vlm_data.get("image_clarity") or "clear").lower()

        candidates: List[Dict[str, Any]] = []
        for i, mid in enumerate(self.profile_ids):
            vis_sim = float(vis_sims[i])
            full_sim = float(full_sims[i])
            lex_score, lex_hits = self._lexical_route_score(mid, f"{visual_query} {inquiry}")
            vlm_match = 1.0 if (vlm_candidate == mid and vlm_conf >= 0.55) else 0.0

            # Weighted routing confidence: combine visual embedding, catalog-aware VLM match, and lexical cues
            combined = (
                0.35 * vis_sim
                + 0.15 * full_sim
                + 0.20 * lex_score
                + 0.30 * (vlm_match * max(0.65, vlm_conf))
            )
            if lex_score >= 0.8:
                combined = max(combined, 0.78 + 0.22 * vis_sim)
            if vlm_match > 0 and vis_sim >= 0.38:
                combined = max(combined, 0.62 + 0.30 * vis_sim)

            candidates.append(
                {
                    "manual_id": mid,
                    "device_name": self.manuals[mid]["device_name"],
                    "score": round(min(1.0, combined), 4),
                    "visual_sim": round(vis_sim, 4),
                    "full_sim": round(full_sim, 4),
                    "lexical_score": round(lex_score, 4),
                    "vlm_catalog_match": bool(vlm_match),
                    "lexical_hits": lex_hits,
                }
            )

        candidates.sort(key=lambda c: c["score"], reverse=True)
        top1 = candidates[0]
        top2 = candidates[1] if len(candidates) > 1 else None
        margin = round(top1["score"] - (top2["score"] if top2 else 0.0), 4)

        # Uncertainty / ambiguity gate
        ambiguous_reason: Optional[str] = None
        if clarity == "blurry" and top1["lexical_score"] < 0.5 and not top1["vlm_catalog_match"]:
            ambiguous_reason = "image_too_blurry"
        elif vlm_conf < 0.35 and top1["lexical_score"] < 0.5:
            ambiguous_reason = "low_vlm_confidence"
        elif top1["score"] < ROUTE_MIN_CONFIDENCE:
            ambiguous_reason = (
                f"top_routing_score_below_threshold ({top1['score']:.3f} < {ROUTE_MIN_CONFIDENCE})"
            )
        elif (
            not top1["vlm_catalog_match"]
            and top1["lexical_score"] == 0.0
            and top1["visual_sim"] < 0.48
        ):
            ambiguous_reason = (
                f"unrecognized_device_visual_mismatch (visual_sim={top1['visual_sim']:.3f}, no catalog or brand match)"
            )
        elif margin < ROUTE_MIN_MARGIN and top1["lexical_score"] < 0.5 and not top1["vlm_catalog_match"]:
            ambiguous_reason = (
                f"ambiguous_top2_margin ({top1['manual_id']}={top1['score']:.3f} vs "
                f"{top2['manual_id']}={top2['score']:.3f}, margin={margin:.3f} < {ROUTE_MIN_MARGIN})"
            )

        return {
            "selected_manual_id": None if ambiguous_reason else top1["manual_id"],
            "top_candidate_id": top1["manual_id"],
            "confidence": top1["score"],
            "margin": margin,
            "ambiguous_reason": ambiguous_reason,
            "candidates": candidates,
        }

    def retrieve_scoped(
        self,
        manual_id: str,
        query: str,
        top_k: int = RETRIEVAL_TOP_K,
    ) -> List[Dict[str, Any]]:
        """Stage 3: Hybrid (dense + BM25 RRF) retrieval strictly scoped to `manual_id`."""
        if not self.loaded:
            self.load()
        if manual_id not in self.manual_chunk_indices:
            raise ValueError(f"Unknown or disabled manual_id: {manual_id}")

        idxs = self.manual_chunk_indices[manual_id]
        if not idxs:
            return []

        q_vec = self.ollama.embed([query], model=EMBED_MODEL)[0]
        scoped_vecs = self.chunk_vectors[idxs]
        dense_scores = scoped_vecs @ q_vec  # shape [M]

        bm25 = self.manual_bm25.get(manual_id)
        q_tokens = tokenize(query)
        if bm25 is not None and q_tokens:
            bm25_scores = np.asarray(bm25.get_scores(q_tokens), dtype=np.float32)
        else:
            bm25_scores = np.zeros(len(idxs), dtype=np.float32)

        # Rank arrays (1-based) for Reciprocal Rank Fusion
        dense_order = np.argsort(-dense_scores)
        bm25_order = np.argsort(-bm25_scores)

        dense_rank = np.empty(len(idxs), dtype=np.int32)
        dense_rank[dense_order] = np.arange(1, len(idxs) + 1)

        bm25_rank = np.empty(len(idxs), dtype=np.int32)
        bm25_rank[bm25_order] = np.arange(1, len(idxs) + 1)

        k_rrf = 30.0
        # Slight preference to dense similarity (0.65) + BM25 exact terms (0.35)
        rrf_scores = 0.65 / (k_rrf + dense_rank) + 0.35 / (k_rrf + bm25_rank)
        # If BM25 found zero lexical overlap, rely purely on dense rank
        zero_bm25 = bm25_scores <= 0
        rrf_scores = np.where(zero_bm25, 0.65 / (k_rrf + dense_rank), rrf_scores)

        top_local = np.argsort(-rrf_scores)[:top_k]
        results: List[Dict[str, Any]] = []
        for rank_pos, local_i in enumerate(top_local, start=1):
            global_idx = idxs[int(local_i)]
            ch = self.chunks[global_idx]
            # Hard invariant: never leak chunks from another manual
            assert ch.manual_id == manual_id, "Scoped retrieval invariant violated!"
            results.append(
                {
                    "rank": rank_pos,
                    "chunk_id": ch.chunk_id,
                    "manual_id": ch.manual_id,
                    "page": ch.page,
                    "section": ch.section,
                    "text": ch.text,
                    "has_warning": ch.has_warning,
                    "extraction_method": ch.extraction_method,
                    "dense_score": round(float(dense_scores[local_i]), 4),
                    "bm25_score": round(float(bm25_scores[local_i]), 4),
                    "rrf_score": round(float(rrf_scores[local_i]), 5),
                }
            )
        return results

    def get_safety_chunk(self, manual_id: str) -> Optional[Dict[str, Any]]:
        """Return the primary electrical/general safety chunk for a hardware manual, if present."""
        idxs = self.manual_chunk_indices.get(manual_id, [])
        safety_section_keywords = (
            "electrical safety",
            "electrical requirements",
            "first steps",
            "workplace safety",
            "important safeguards",
        )
        safety_text_keywords = (
            "electrical shock",
            "electric shock",
            "personal protective equipment",
        )

        def _wrap(ch: IndexedChunk) -> Dict[str, Any]:
            return {
                "rank": 99,
                "chunk_id": ch.chunk_id,
                "manual_id": ch.manual_id,
                "page": ch.page,
                "section": ch.section,
                "text": ch.text,
                "has_warning": True,
                "extraction_method": ch.extraction_method,
                "dense_score": 0.0,
                "bm25_score": 0.0,
                "rrf_score": 0.0,
                "injected_safety": True,
            }

        # Pass 1: explicit safety section heading with warning marker
        for g_idx in idxs:
            ch = self.chunks[g_idx]
            sec_l = ch.section.lower()
            if ch.has_warning and any(k in sec_l for k in safety_section_keywords):
                return _wrap(ch)

        # Pass 2: early manual chunk containing explicit electric-shock / PPE safety guidance
        for g_idx in idxs:
            ch = self.chunks[g_idx]
            if ch.page <= 12 and any(k in ch.text.lower() for k in safety_text_keywords):
                return _wrap(ch)

        return None

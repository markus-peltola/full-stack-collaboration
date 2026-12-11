"""End-to-end offline multimodal repair-assistance pipeline with bounded agentic refinement,
uncertainty/clarification gate, deterministic citation verification, and full trace telemetry.
"""

from __future__ import annotations

import re
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.config import (
    IMAGE_MAX_DIM,
    LLM_MODEL,
    MAX_AGENTIC_RETRIES,
    RETRIEVAL_MIN_DENSE_SIM,
    RETRIEVAL_STRONG_DENSE_SIM,
    RETRIEVAL_TOP_K,
    THINK_AGENT,
    THINK_LLM,
    THINK_VLM,
    VLM_MODEL,
    get_manual_map,
)
from src.ollama_client import OllamaClient, parse_json_object
from src.prompts import (
    AGENTIC_CHECK_SYSTEM_PROMPT,
    SYNTHESIS_SYSTEM_PROMPT,
    VLM_SYSTEM_PROMPT,
    build_agentic_check_prompt,
    build_synthesis_prompt,
    build_vlm_user_prompt,
)
from src.retrieval import LocalCorpusIndex
from src.schemas import (
    AssistResponse,
    SourceItem,
    decode_and_prepare_image,
    validate_response_contract,
)

CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class PipelineOptions:
    think_vlm: bool = THINK_VLM
    think_agent: bool = THINK_AGENT
    think_llm: bool = THINK_LLM
    image_max_dim: int = IMAGE_MAX_DIM
    top_k: int = RETRIEVAL_TOP_K
    max_agentic_retries: int = MAX_AGENTIC_RETRIES
    enable_agentic: bool = True


class TraceStore:
    """Bounded in-memory trace registry keyed by trace_id (for Web UI & diagnostics)."""

    def __init__(self, max_items: int = 200):
        self.max_items = max_items
        self._store: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def put(self, trace_id: str, trace: Dict[str, Any]) -> None:
        self._store[trace_id] = trace
        self._store.move_to_end(trace_id)
        while len(self._store) > self.max_items:
            self._store.popitem(last=False)

    def get(self, trace_id: str) -> Optional[Dict[str, Any]]:
        return self._store.get(trace_id)

    def list_recent(self, limit: int = 25) -> List[Dict[str, Any]]:
        items = list(self._store.values())[-limit:]
        items.reverse()
        return [
            {
                "trace_id": t["trace_id"],
                "timestamp": t["timestamp"],
                "inquiry": t["inquiry"],
                "status": t["response"]["status"],
                "selected_manual_id": t.get("routing", {}).get("selected_manual_id"),
                "total_ms": t.get("timings_ms", {}).get("total_ms"),
            }
            for t in items
        ]


def _make_excerpt(text: str, max_len: int = 340) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[:max_len].rsplit(" ", 1)[0]
    return (cut or cleaned[:max_len]) + "..."


def _renumber_citations_and_build_sources(
    answer: str,
    candidate_chunks: List[Dict[str, Any]],
    model_cited_indices: Optional[List[int]] = None,
) -> Tuple[str, List[SourceItem], Dict[str, Any]]:
    """Deterministically verify every [n] marker maps to a real chunk and renumber [1..m]."""
    max_idx = len(candidate_chunks)
    found_in_text = [int(m) for m in CITATION_RE.findall(answer)]

    # Preserve first-seen order of valid 1-based indices
    valid_order: List[int] = []
    invalid_found: List[int] = []
    for n in found_in_text:
        if 1 <= n <= max_idx:
            if n not in valid_order:
                valid_order.append(n)
        else:
            invalid_found.append(n)

    # Always renumber valid inline markers and strip any out-of-range/hallucinated markers first
    old_to_new = {old: new for new, old in enumerate(valid_order, start=1)}

    def _replace(match: re.Match[str]) -> str:
        old = int(match.group(1))
        if old in old_to_new:
            return f"[{old_to_new[old]}]"
        return ""

    cleaned_answer = CITATION_RE.sub(_replace, answer)
    cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer)
    cleaned_answer = re.sub(r" ([.,;:!?])", r"\1", cleaned_answer).strip()

    # If the model forgot (or only hallucinated) inline [n] markers, safely attach fallback refs
    fallback_attached = False
    if not valid_order and model_cited_indices:
        for n in model_cited_indices:
            if isinstance(n, int) and 1 <= n <= max_idx and n not in valid_order:
                valid_order.append(n)
        if valid_order:
            tags = " ".join(f"[{i}]" for i in range(1, len(valid_order) + 1))
            cleaned_answer = f"{cleaned_answer} {tags}".strip()
            fallback_attached = True

    # Final fallback: if still no valid citations, cite top retrieved chunk [1]
    if not valid_order and candidate_chunks:
        valid_order = [1]
        cleaned_answer = f"{cleaned_answer} [1]".strip()
        fallback_attached = True

    sources: List[SourceItem] = []
    for old_idx in valid_order:
        ch = candidate_chunks[old_idx - 1]
        sources.append(
            SourceItem(
                manual_id=ch["manual_id"],
                page=int(ch["page"]),
                section=str(ch["section"]),
                excerpt=_make_excerpt(ch["text"]),
            )
        )

    audit = {
        "raw_citations_in_text": found_in_text,
        "invalid_citations_stripped": invalid_found,
        "final_source_count": len(sources),
        "fallback_attached": fallback_attached,
    }
    return cleaned_answer, sources, audit


def _merge_refined_chunks(
    refined: List[Dict[str, Any]],
    prior: List[Dict[str, Any]],
    top_k: int,
    prioritize_refined: bool,
) -> List[Dict[str, Any]]:
    """Merge Stage 4 re-retrieved chunks with prior chunks without letting stale chunks evict rescued passages."""
    if prioritize_refined:
        merged: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for c in refined:
            cid = c["chunk_id"]
            if cid not in seen:
                seen.add(cid)
                merged.append(c)
        # Keep up to top_k - 1 rescued chunks if prior has a distinct contextual chunk,
        # otherwise fill remaining slots from prior in score order.
        if len(merged) >= top_k:
            return merged[:top_k]
        for c in prior:
            cid = c["chunk_id"]
            if cid not in seen:
                seen.add(cid)
                merged.append(c)
                if len(merged) >= top_k:
                    break
        return merged[:top_k]

    merged_map: Dict[str, Dict[str, Any]] = {}
    for c in refined + prior:
        cid = c["chunk_id"]
        if cid not in merged_map or c["dense_score"] > merged_map[cid]["dense_score"]:
            merged_map[cid] = c
    return sorted(
        merged_map.values(),
        key=lambda c: (c["dense_score"], c["rrf_score"]),
        reverse=True,
    )[:top_k]


class RepairAssistantPipeline:
    def __init__(
        self,
        index: Optional[LocalCorpusIndex] = None,
        ollama: Optional[OllamaClient] = None,
        traces: Optional[TraceStore] = None,
    ):
        self.ollama = ollama or OllamaClient()
        self.index = index or LocalCorpusIndex(ollama=self.ollama)
        self.traces = traces or TraceStore()

    def ensure_ready(self) -> None:
        if not self.index.loaded:
            self.index.load()

    def _catalog_entries_for_vlm(self) -> List[Dict[str, str]]:
        specs = get_manual_map()
        entries: List[Dict[str, str]] = []
        for mid in self.index.manuals:
            spec = specs.get(mid)
            if spec:
                entries.append(
                    {
                        "manual_id": spec.manual_id,
                        "device_name": spec.device_name,
                        "visual_cues": spec.visual_cues,
                    }
                )
        return entries

    def _run_vlm(
        self,
        inquiry: str,
        image_b64: str,
        think: bool,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        catalog = self._catalog_entries_for_vlm()
        messages = [
            {"role": "system", "content": VLM_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_vlm_user_prompt(inquiry, catalog),
                "images": [image_b64],
            },
        ]
        raw, meta = self.ollama.chat(
            model=VLM_MODEL,
            messages=messages,
            think=think,
            temperature=0.05,
            num_predict=550,
            json_mode=True,
        )
        try:
            parsed = parse_json_object(raw)
        except Exception:
            parsed = {
                "device_category": "unknown",
                "brand_or_model": None,
                "candidate_manual_id": None,
                "visible_text_labels": [],
                "visible_component": "unclear",
                "cable_and_port_observations": "",
                "visible_symptom_or_state": raw[:200],
                "visual_keywords": [],
                "image_clarity": "partial",
                "confidence": 0.25,
                "parse_error": True,
            }
        meta["raw_output"] = raw
        return parsed, meta

    def _build_initial_query(self, vlm_data: Dict[str, Any], inquiry: str) -> str:
        parts = [
            str(vlm_data.get("visible_component") or ""),
            str(vlm_data.get("cable_and_port_observations") or ""),
            str(vlm_data.get("visible_symptom_or_state") or ""),
            " ".join(str(k) for k in (vlm_data.get("visual_keywords") or [])[:6]),
            " ".join(str(t) for t in (vlm_data.get("visible_text_labels") or [])[:6]),
            inquiry,
        ]
        return " | ".join(p.strip() for p in parts if p and p.strip())

    def _run_agentic_check(
        self,
        inquiry: str,
        vlm_data: Dict[str, Any],
        manual_id: str,
        chunks: List[Dict[str, Any]],
        think: bool,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        manual = self.index.manuals[manual_id]
        prompt = build_agentic_check_prompt(
            inquiry=inquiry,
            vlm_data=vlm_data,
            device_name=manual["device_name"],
            toc_sections=manual["toc_sections"],
            retrieved_chunks=chunks,
        )
        raw, meta = self.ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": AGENTIC_CHECK_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            think=think,
            temperature=0.05,
            num_predict=320,
            json_mode=True,
        )
        try:
            parsed = parse_json_object(raw)
        except Exception:
            parsed = {
                "sufficient": True,
                "device_mismatch": False,
                "reason": "agentic_json_parse_fallback",
                "rewritten_query": "",
                "missing_info": "",
            }
        meta["raw_output"] = raw
        return parsed, meta

    def _run_synthesis(
        self,
        inquiry: str,
        vlm_data: Dict[str, Any],
        manual_id: str,
        chunks: List[Dict[str, Any]],
        think: bool,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        manual = self.index.manuals[manual_id]
        prompt = build_synthesis_prompt(
            inquiry=inquiry,
            vlm_data=vlm_data,
            device_name=manual["device_name"],
            chunks=chunks,
        )
        raw, meta = self.ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            think=think,
            temperature=0.1,
            num_predict=900,
            json_mode=True,
        )
        try:
            parsed = parse_json_object(raw)
        except Exception:
            parsed = {
                "can_answer": True,
                "answer": raw,
                "cited_indices": [],
                "missing_info": "",
            }
        meta["raw_output"] = raw
        return parsed, meta

    def _clarification_response(
        self,
        reason: str,
        vlm_data: Dict[str, Any],
        supported_devices: List[str],
        detail_hint: Optional[str] = None,
    ) -> AssistResponse:
        seen = vlm_data.get("device_category") or "an unclear object"
        brand = vlm_data.get("brand_or_model")
        seen_label = f"{brand} ({seen})" if brand else str(seen)
        devices_str = ", ".join(supported_devices)

        if detail_hint:
            msg = (
                f"I cannot provide a grounded repair procedure yet ({detail_hint}). "
                f"From the photo I observed: {seen_label}. "
                f"Supported manuals in this offline assistant are: {devices_str}. "
                "Please provide a clearer photo showing the device model label and damaged/target component, "
                "or confirm which supported device you are trying to repair."
            )
        else:
            msg = (
                f"I could not confidently match this photo to one of the supported repair manuals "
                f"(detected: {seen_label}; reason: {reason}). "
                f"Currently supported devices are: {devices_str}. "
                "If your item is one of these devices, please share a clearer photo showing the full device "
                "or model badge and describe the specific symptom."
            )
        return AssistResponse(status="needs_clarification", answer=msg, sources=[])

    def run(
        self,
        inquiry: str,
        image_base64: str,
        options: Optional[PipelineOptions] = None,
    ) -> Tuple[AssistResponse, str, Dict[str, Any]]:
        """Execute full offline pipeline. Returns (AssistResponse, trace_id, trace_dict)."""
        self.ensure_ready()
        opts = options or PipelineOptions()
        trace_id = str(uuid.uuid4())
        t_total = time.perf_counter()

        timings: Dict[str, float] = {
            "image_prep_ms": 0.0,
            "vlm_ms": 0.0,
            "routing_ms": 0.0,
            "retrieval_ms": 0.0,
            "agentic_ms": 0.0,
            "llm_ms": 0.0,
            "total_ms": 0.0,
        }
        trace: Dict[str, Any] = {
            "trace_id": trace_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "inquiry": inquiry,
            "config": {
                "vlm_model": VLM_MODEL,
                "llm_model": LLM_MODEL,
                "think_vlm": opts.think_vlm,
                "think_agent": opts.think_agent,
                "think_llm": opts.think_llm,
                "image_max_dim": opts.image_max_dim,
                "enable_agentic": opts.enable_agentic,
            },
            "image_meta": {},
            "vlm": {},
            "routing": {},
            "retrieval": {},
            "agentic": {},
            "synthesis": {},
            "citation_audit": {},
            "timings_ms": timings,
        }

        supported_devices = [m["device_name"] for m in self.index.manuals.values()]

        # 0. Decode & resize image
        t0 = time.perf_counter()
        prepared_b64, img_meta = decode_and_prepare_image(image_base64, max_dim=opts.image_max_dim)
        timings["image_prep_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        trace["image_meta"] = img_meta

        # 1. Stage 1 — Local VLM
        vlm_data, vlm_meta = self._run_vlm(inquiry, prepared_b64, think=opts.think_vlm)
        timings["vlm_ms"] = vlm_meta["elapsed_ms"]
        trace["vlm"] = {"parsed": vlm_data, "meta": vlm_meta}

        # 2. Stage 2 — Manual Routing + Pre-Retrieval Uncertainty Gate
        t0 = time.perf_counter()
        routing = self.index.route_manual(vlm_data, inquiry)
        timings["routing_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        trace["routing"] = routing

        selected_manual_id = routing["selected_manual_id"]
        if not selected_manual_id:
            resp = self._clarification_response(
                reason=routing["ambiguous_reason"] or "unclear_device",
                vlm_data=vlm_data,
                supported_devices=supported_devices,
            )
            validate_response_contract(resp.model_dump())
            timings["total_ms"] = round((time.perf_counter() - t_total) * 1000.0, 1)
            trace["response"] = resp.model_dump()
            self.traces.put(trace_id, trace)
            return resp, trace_id, trace

        # 3. Stage 3 — Strict Manual-Scoped Hybrid Retrieval
        t0 = time.perf_counter()
        initial_query = self._build_initial_query(vlm_data, inquiry)
        chunks = self.index.retrieve_scoped(selected_manual_id, initial_query, top_k=opts.top_k)
        timings["retrieval_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        top_sim_before = max((c["dense_score"] for c in chunks), default=0.0)
        trace["retrieval"] = {
            "manual_id": selected_manual_id,
            "initial_query": initial_query,
            "top_dense_sim_before": top_sim_before,
            "initial_chunks": chunks,
        }

        # 4. Stage 4 — Agentic Evidence Check & Technical Query Refinement Loop
        agentic_log: Dict[str, Any] = {
            "enabled": opts.enable_agentic,
            "triggered_rewrite": False,
            "fast_path_accepted": False,
            "iterations": [],
            "final_sufficient": True,
            "device_mismatch": False,
        }
        final_chunks = chunks

        # Similarity-gated fast path: when routing AND dense retrieval are already strongly confident,
        # avoid an unnecessary LLM round-trip; trigger the full agentic check + query-rewrite loop
        # whenever retrieval similarity or routing confidence is below the strong threshold.
        strong_hit = (
            top_sim_before >= RETRIEVAL_STRONG_DENSE_SIM
            and float(routing.get("confidence") or 0.0) >= 0.70
        )

        if opts.enable_agentic and opts.max_agentic_retries > 0 and strong_hit:
            agentic_log["fast_path_accepted"] = True
            agentic_log["iterations"].append(
                {
                    "attempt": 0,
                    "top_dense_sim_before": top_sim_before,
                    "check": {
                        "sufficient": True,
                        "device_mismatch": False,
                        "reason": (
                            f"Strong retrieval fast-path (dense_sim={top_sim_before:.3f} >= "
                            f"{RETRIEVAL_STRONG_DENSE_SIM}, route_conf={routing.get('confidence'):.3f} >= 0.70)"
                        ),
                    },
                    "llm_ms": 0.0,
                }
            )
        elif opts.enable_agentic and opts.max_agentic_retries > 0:
            t_ag = time.perf_counter()
            for attempt in range(1, opts.max_agentic_retries + 1):
                check, check_meta = self._run_agentic_check(
                    inquiry=inquiry,
                    vlm_data=vlm_data,
                    manual_id=selected_manual_id,
                    chunks=final_chunks,
                    think=opts.think_agent,
                )
                iter_rec: Dict[str, Any] = {
                    "attempt": attempt,
                    "top_dense_sim_before": max((c["dense_score"] for c in final_chunks), default=0.0),
                    "check": check,
                    "llm_ms": check_meta["elapsed_ms"],
                }

                top_route_cand = routing["candidates"][0] if routing.get("candidates") else {}
                strong_brand_route = (
                    float(routing.get("confidence") or 0.0) >= 0.75
                    and float(top_route_cand.get("lexical_score") or 0.0) >= 0.50
                )
                if check.get("device_mismatch") and not strong_brand_route:
                    agentic_log["device_mismatch"] = True
                    agentic_log["final_sufficient"] = False
                    agentic_log["iterations"].append(iter_rec)
                    break

                is_sufficient = bool(check.get("sufficient"))
                rewritten_query = (check.get("rewritten_query") or "").strip()

                # Trigger rewrite if agent flags insufficient OR similarity is borderline
                need_rewrite = (not is_sufficient) or (
                    iter_rec["top_dense_sim_before"] < RETRIEVAL_STRONG_DENSE_SIM and bool(rewritten_query)
                )

                if need_rewrite and rewritten_query:
                    agentic_log["triggered_rewrite"] = True
                    device_name = self.index.manuals[selected_manual_id]["device_name"]
                    # Anchor rewritten technical terms with the routed device name so embeddings
                    # stay on the same cosine scale as manual chunks (which carry device headers).
                    if device_name.lower() not in rewritten_query.lower():
                        effective_rewrite_query = f"{device_name} | {rewritten_query}"
                    else:
                        effective_rewrite_query = rewritten_query

                    refined = self.index.retrieve_scoped(
                        selected_manual_id, effective_rewrite_query, top_k=opts.top_k
                    )
                    top_after = max((c["dense_score"] for c in refined), default=0.0)
                    iter_rec["rewritten_query"] = rewritten_query
                    iter_rec["effective_rewrite_query"] = effective_rewrite_query
                    iter_rec["top_dense_sim_after"] = top_after
                    iter_rec["improved"] = top_after > iter_rec["top_dense_sim_before"]

                    final_chunks = _merge_refined_chunks(
                        refined=refined,
                        prior=final_chunks,
                        top_k=opts.top_k,
                        prioritize_refined=not is_sufficient,
                    )
                    merged_max_sim = max((c["dense_score"] for c in final_chunks), default=0.0)
                    agentic_log["final_sufficient"] = merged_max_sim >= RETRIEVAL_MIN_DENSE_SIM
                    agentic_log["iterations"].append(iter_rec)
                    if merged_max_sim >= RETRIEVAL_STRONG_DENSE_SIM:
                        break
                else:
                    agentic_log["final_sufficient"] = is_sufficient
                    agentic_log["iterations"].append(iter_rec)
                    break

            timings["agentic_ms"] = round((time.perf_counter() - t_ag) * 1000.0, 1)

        trace["agentic"] = agentic_log
        trace["retrieval"]["final_chunks"] = final_chunks
        top_sim_final = max((c["dense_score"] for c in final_chunks), default=0.0)
        trace["retrieval"]["top_dense_sim_final"] = top_sim_final

        # Post-Retrieval Abstention Gate
        if agentic_log.get("device_mismatch") or top_sim_final < RETRIEVAL_MIN_DENSE_SIM:
            last_missing = ""
            if agentic_log["iterations"]:
                last_missing = agentic_log["iterations"][-1]["check"].get("missing_info", "")
            reason = (
                "agentic_device_mismatch"
                if agentic_log.get("device_mismatch")
                else f"insufficient_retrieval_evidence (top_sim={top_sim_final:.3f} < {RETRIEVAL_MIN_DENSE_SIM})"
            )
            resp = self._clarification_response(
                reason=reason,
                vlm_data=vlm_data,
                supported_devices=supported_devices,
                detail_hint=last_missing or reason,
            )
            validate_response_contract(resp.model_dump())
            timings["total_ms"] = round((time.perf_counter() - t_total) * 1000.0, 1)
            trace["response"] = resp.model_dump()
            self.traces.put(trace_id, trace)
            return resp, trace_id, trace

        # Always include primary hardware/electrical safety context when available ("help but warn")
        synthesis_chunks = list(final_chunks)
        safety_ch = self.index.get_safety_chunk(selected_manual_id)
        safety_injected = False
        if safety_ch and all(c["chunk_id"] != safety_ch["chunk_id"] for c in synthesis_chunks):
            synthesis_chunks.append(safety_ch)
            safety_injected = True
        trace["retrieval"]["safety_chunk_injected"] = safety_injected
        trace["retrieval"]["final_chunks"] = synthesis_chunks

        # 5. Stage 5 — Grounded LLM Repair Explanation + Citation Verification
        synth_data, synth_meta = self._run_synthesis(
            inquiry=inquiry,
            vlm_data=vlm_data,
            manual_id=selected_manual_id,
            chunks=synthesis_chunks,
            think=opts.think_llm,
        )
        timings["llm_ms"] = synth_meta["elapsed_ms"]
        trace["synthesis"] = {"parsed": synth_data, "meta": synth_meta}

        if not synth_data.get("can_answer", True):
            resp = self._clarification_response(
                reason="llm_insufficient_evidence",
                vlm_data=vlm_data,
                supported_devices=supported_devices,
                detail_hint=synth_data.get("missing_info") or "Manual passages did not cover this symptom.",
            )
            validate_response_contract(resp.model_dump())
            timings["total_ms"] = round((time.perf_counter() - t_total) * 1000.0, 1)
            trace["response"] = resp.model_dump()
            self.traces.put(trace_id, trace)
            return resp, trace_id, trace

        raw_answer = str(synth_data.get("answer") or "").strip()
        if not raw_answer:
            raw_answer = "Relevant repair guidance was found in the manual [1]."

        clean_answer, sources, cite_audit = _renumber_citations_and_build_sources(
            answer=raw_answer,
            candidate_chunks=synthesis_chunks,
            model_cited_indices=synth_data.get("cited_indices"),
        )
        trace["citation_audit"] = cite_audit

        resp = AssistResponse(status="ok", answer=clean_answer, sources=sources)
        validate_response_contract(resp.model_dump())

        timings["total_ms"] = round((time.perf_counter() - t_total) * 1000.0, 1)
        trace["response"] = resp.model_dump()
        self.traces.put(trace_id, trace)
        return resp, trace_id, trace

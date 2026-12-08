"""Offline PDF ingestion pipeline: layout-sorted extraction, quality gate, Vision OCR fallback,
safety-aware chunking, and local hybrid index (NumPy dense vectors + BM25 + SQLite metadata).
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf
import numpy as np

from src.config import (
    CHUNK_MAX_CHARS,
    CHUNK_OVERLAP_CHARS,
    CHUNK_TARGET_CHARS,
    EMBED_MODEL,
    EXTRACTED_DIR,
    INDEX_DIR,
    ManualSpec,
    get_active_manuals,
)
from src.ocr import ocr_pdf_pages
from src.ollama_client import OllamaClient

COMMON_ENGLISH_WORDS = {
    "the", "and", "to", "of", "in", "is", "for", "with", "be", "on", "or", "not",
    "this", "that", "from", "are", "as", "by", "at", "it", "if", "will", "can",
    "use", "remove", "power", "check", "screw", "turn", "switch", "battery", "cover",
    "warning", "caution", "manual", "service", "repair", "device", "press", "connect",
    "when", "do", "your", "into", "before", "after", "make", "sure", "set", "all",
}

WARNING_RE = re.compile(
    r"\b(DANGER|WARNINGS?|CAUTION|IMPORTANT|ELECTRIC(?:AL)?\s+SHOCK|RISK\s+OF\s+EXPLOSION|ESD)\b",
    re.IGNORECASE,
)

BOILERPLATE_LINE_RES = [
    re.compile(r"^Downloaded from www\.Manualslib\.com.*$", re.IGNORECASE),
    re.compile(r"^©\s*\d{4}\s*Apple Inc\..*$", re.IGNORECASE),
    re.compile(r"^\d{3}-\d{5}-[A-Z]\s*\|\s*\d+$"),
    re.compile(r"^\s*-\s*\d+\s*-\s*$"),
    re.compile(r"^\d+\s+of\s+\d+$", re.IGNORECASE),
    re.compile(r"^M\d{7}Rev[A-Z]$"),
    re.compile(r"^W\d{8}$"),
]

# Section heading detectors for manuals without PDF bookmarks
XBOX_HEADING_RE = re.compile(
    r"^(Introduction|General Information, Precautions, and Warnings|Required Electronic Service Tools|"
    r"Illustrated Service Parts List|Genuine Microsoft Replacement Parts|Perform leakage test.*|"
    r"XBOX Testing Process.*|Rear Enclosure.*|Foot Replacement.*|Fan Replacement Process|"
    r"Optical Disc Drive.*|Front Enclosure.*|Accessory Board.*|Power Supply.*|PSU.*|"
    r"Network Board.*|Motherboard.*|Procedure\s*[–-]\s*(?:Removal|Installation).*)$",
    re.IGNORECASE,
)

KITCHENAID_HEADING_RE = re.compile(
    r"^(INTRODUCTION|IMPORTANT SERVICE WORKPLACE SAFETY RECOMMENDATIONS|IMPORTANT SAFEGUARDS|"
    r"LIST OF TOOLS REQUIRED.*|ELECTRICAL REQUIREMENTS|GENERAL INFORMATION|THEORY OF OPERATION|"
    r"GEAR\s*CASE LUBRICATION|TESTING THE STAND MIXER|SERVICE PROCEDURE|"
    r"SECTION\s+\d+\b.*|APPENDIX\s+[A-D]\b.*|REPAIRS TO .*|DISASSEMBLY OF .*|"
    r"ADJUSTING THE STAND MIXER SPEEDS|TROUBLESHOOTING .*)$",
    re.IGNORECASE,
)


@dataclass
class ExtractedPage:
    page: int  # 1-based PDF page number
    text: str
    section: str
    extraction_method: str  # "native" | "ocr"
    quality_reason: str
    native_char_count: int
    common_word_ratio: float
    has_warning: bool


@dataclass
class ChunkRecord:
    chunk_id: str
    manual_id: str
    device_name: str
    page: int
    section: str
    text: str
    embed_text: str
    has_warning: bool
    extraction_method: str


def clean_text(raw: str) -> str:
    """Remove repeating footers/watermarks and normalize whitespace."""
    lines = []
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        s = line.strip()
        if not s:
            lines.append("")
            continue
        if any(pat.match(s) for pat in BOILERPLATE_LINE_RES):
            continue
        # Remove object replacement character U+FFFC left by inline icons
        s = s.replace("\ufffc", " ").strip()
        s = re.sub(r"[ \t]{2,}", " ", s)
        if s:
            lines.append(s)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def assess_native_quality(cleaned_text: str, page: pymupdf.Page) -> Tuple[bool, str, float]:
    """Return (needs_ocr, reason, common_word_ratio)."""
    chars = len(cleaned_text)
    words = re.findall(r"[A-Za-z]{2,}", cleaned_text)
    word_count = len(words)
    common_hits = sum(1 for w in words if w.lower() in COMMON_ENGLISH_WORDS)
    common_ratio = (common_hits / word_count) if word_count > 0 else 0.0

    # Check for control characters caused by broken ToUnicode font maps (e.g. \x03)
    ctrl_chars = sum(1 for ch in cleaned_text if ord(ch) < 32 and ch not in ("\n", "\t"))
    if ctrl_chars >= 3:
        return True, "garbled_control_chars", round(common_ratio, 4)

    # Check if page has significant embedded images
    images = page.get_images(full=True)
    has_images = len(images) > 0

    # Detect broken custom font encoding / Caesar-shifted mojibake (e.g., KitchenAid)
    if chars >= 40 and word_count >= 5 and common_ratio < 0.04:
        return True, "garbled_font_encoding", round(common_ratio, 4)

    # Detect sparse/image-only pages (e.g., scanned pages or image-only tables in Xbox)
    if chars < 90 and has_images:
        return True, "low_text_with_images", round(common_ratio, 4)

    # Detect high non-alphanumeric symbol density (broken ToUnicode map with few alpha words)
    if chars >= 80 and word_count < 8:
        return True, "symbol_heavy_mojibake", round(common_ratio, 4)

    return False, "native_ok", round(common_ratio, 4)


def extract_page_layout_sorted(page: pymupdf.Page) -> str:
    """Extract text in visual top-to-bottom, left-to-right reading order using PyMuPDF blocks."""
    blocks = page.get_text("blocks", sort=True)
    parts: List[str] = []
    for b in blocks:
        # b = (x0, y0, x1, y1, text, block_no, block_type)
        if len(b) >= 7 and b[6] == 0:  # text block
            txt = (b[4] or "").strip()
            if txt:
                parts.append(txt)
    return "\n\n".join(parts)


def build_toc_page_map(doc: pymupdf.Document) -> Dict[int, str]:
    """Map 1-based page number -> hierarchical section label from PDF outline bookmarks."""
    toc = doc.get_toc(simple=True)  # list of [level, title, page]
    if not toc:
        return {}

    # Track current heading stack per page
    page_sections: Dict[int, str] = {}
    stack: List[Tuple[int, str]] = []
    toc_sorted = sorted(
        [(lvl, title.strip(), pno) for lvl, title, pno in toc if pno >= 1 and title.strip()],
        key=lambda x: x[2],
    )
    toc_idx = 0
    for pno in range(1, doc.page_count + 1):
        while toc_idx < len(toc_sorted) and toc_sorted[toc_idx][2] <= pno:
            lvl, title, _ = toc_sorted[toc_idx]
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, title))
            toc_idx += 1
        if stack:
            # Keep last 2 levels for concise, readable section citation
            labels = [t for _, t in stack[-2:]]
            page_sections[pno] = " > ".join(labels)
    return page_sections


def infer_section_from_text(
    manual_id: str,
    text: str,
    prev_section: str,
    toc_section: Optional[str],
) -> str:
    if toc_section:
        return toc_section

    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if manual_id == "kitchenaid-mixer":
        # Prefer explicit SECTION / APPENDIX titles
        for i, ln in enumerate(lines):
            m = re.match(r"^(SECTION\s+\d+|APPENDIX\s+[A-D])$", ln, re.IGNORECASE)
            if m and i + 1 < len(lines):
                nxt = lines[i + 1]
                if len(nxt) < 85:
                    return f"{ln.upper()}: {nxt}"
            if KITCHENAID_HEADING_RE.match(ln) and len(ln) < 95:
                return ln
        return prev_section or "Service/Repair Manual"

    if manual_id == "xbox-series-x":
        for ln in lines[:12]:
            if XBOX_HEADING_RE.match(ln) and len(ln) < 85 and ". " not in ln and not ln.endswith("."):
                return ln
        return prev_section or "Xbox Series X Service Guide"

    # Generic fallback: first short title-like line
    for ln in lines[:6]:
        if 4 <= len(ln) <= 75 and not ln.endswith("."):
            return ln
    return prev_section or "General"


def extract_manual(spec: ManualSpec, force_reextract: bool = False) -> Dict[str, Any]:
    """Extract all pages of a PDF with automatic quality gate + offline Apple Vision OCR."""
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = EXTRACTED_DIR / f"{spec.manual_id}.json"

    if cache_path.exists() and not force_reextract:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("pdf_mtime") == spec.pdf_path.stat().st_mtime:
            return cached

    t0 = time.perf_counter()
    doc = pymupdf.open(str(spec.pdf_path))
    page_count = doc.page_count
    toc_map = build_toc_page_map(doc)

    native_texts: Dict[int, str] = {}
    quality_info: Dict[int, Tuple[bool, str, float, int]] = {}
    ocr_needed_pages: List[int] = []

    for idx in range(page_count):
        pno = idx + 1
        page = doc.load_page(idx)
        raw_native = extract_page_layout_sorted(page)
        cleaned = clean_text(raw_native)
        needs_ocr, reason, common_ratio = assess_native_quality(cleaned, page)
        if spec.force_ocr and not needs_ocr:
            needs_ocr = True
            reason = "forced_ocr"
        native_texts[pno] = cleaned
        quality_info[pno] = (needs_ocr, reason, common_ratio, len(cleaned))
        if needs_ocr:
            ocr_needed_pages.append(pno)
    doc.close()

    ocr_texts: Dict[int, str] = {}
    if ocr_needed_pages:
        print(f"  [OCR] {spec.manual_id}: running offline Apple Vision OCR on {len(ocr_needed_pages)}/{page_count} pages...")
        raw_ocr = ocr_pdf_pages(spec.pdf_path, ocr_needed_pages)
        for pno, txt in raw_ocr.items():
            ocr_texts[pno] = clean_text(txt)

    pages_out: List[ExtractedPage] = []
    prev_section = ""
    for pno in range(1, page_count + 1):
        needs_ocr, reason, common_ratio, native_chars = quality_info[pno]
        if needs_ocr:
            final_text = ocr_texts.get(pno, "") or native_texts[pno]
            method = "ocr"
        else:
            final_text = native_texts[pno]
            method = "native"

        section = infer_section_from_text(
            spec.manual_id,
            final_text,
            prev_section=prev_section,
            toc_section=toc_map.get(pno),
        )
        prev_section = section
        has_warn = bool(WARNING_RE.search(final_text))
        pages_out.append(
            ExtractedPage(
                page=pno,
                text=final_text,
                section=section,
                extraction_method=method,
                quality_reason=reason,
                native_char_count=native_chars,
                common_word_ratio=common_ratio,
                has_warning=has_warn,
            )
        )

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload = {
        "manual_id": spec.manual_id,
        "filename": spec.filename,
        "device_name": spec.device_name,
        "pdf_mtime": spec.pdf_path.stat().st_mtime,
        "page_count": page_count,
        "ocr_page_count": len(ocr_needed_pages),
        "native_page_count": page_count - len(ocr_needed_pages),
        "extraction_seconds": elapsed_s,
        "toc_sections": sorted(set(p.section for p in pages_out if p.section)),
        "pages": [asdict(p) for p in pages_out],
    }
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _split_paragraphs_safety_aware(text: str) -> List[str]:
    """Split page text into target-sized chunks without detaching WARNING/CAUTION headers."""
    if len(text) <= CHUNK_MAX_CHARS:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) == 1:
        paragraphs = [ln.strip() for ln in text.split("\n") if ln.strip()]

    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0

    for para in paragraphs:
        p_len = len(para)
        # If current buffer ends with a short alert header, force-keep next paragraph attached
        prev_is_alert_header = bool(cur and len(cur[-1]) < 45 and WARNING_RE.search(cur[-1]))
        if cur and not prev_is_alert_header and (cur_len + p_len + 2 > CHUNK_TARGET_CHARS):
            chunks.append("\n\n".join(cur))
            # Retain small overlap from previous chunk tail
            tail = cur[-1]
            if len(tail) <= CHUNK_OVERLAP_CHARS:
                cur = [tail, para]
                cur_len = len(tail) + p_len + 2
            else:
                cur = [para]
                cur_len = p_len
        else:
            cur.append(para)
            cur_len += p_len + 2

    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def chunk_manual(spec: ManualSpec, extracted: Dict[str, Any]) -> List[ChunkRecord]:
    """Convert extracted pages into citation-ready, safety-aware chunks."""
    chunks: List[ChunkRecord] = []
    chunk_counter = 0

    for page_obj in extracted["pages"]:
        pno = page_obj["page"]
        text = (page_obj["text"] or "").strip()
        section = page_obj["section"] or "General"
        method = page_obj["extraction_method"]

        # Skip nearly empty cover/blank pages (< 35 chars)
        if len(text) < 35:
            continue

        sub_items = [(section, seg) for seg in _split_paragraphs_safety_aware(text)]

        for sub_section, seg_text in sub_items:
            seg_text = seg_text.strip()
            if len(seg_text) < 25:
                continue
            chunk_counter += 1
            cid = f"{spec.manual_id}::p{pno:03d}::c{chunk_counter:04d}"
            has_warn = bool(WARNING_RE.search(seg_text))
            embed_text = (
                f"Device: {spec.device_name}\n"
                f"Section: {sub_section}\n"
                f"PDF Page: {pno}\n"
                f"{seg_text}"
            )
            chunks.append(
                ChunkRecord(
                    chunk_id=cid,
                    manual_id=spec.manual_id,
                    device_name=spec.device_name,
                    page=pno,
                    section=sub_section,
                    text=seg_text,
                    embed_text=embed_text,
                    has_warning=has_warn,
                    extraction_method=method,
                )
            )
    return chunks


def save_index(
    manuals_meta: List[Dict[str, Any]],
    chunks: List[ChunkRecord],
    chunk_vectors: np.ndarray,
    profile_vectors: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Persist SQLite metadata + NumPy vector matrices + corpus stats."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    db_path = INDEX_DIR / "corpus.db"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE manuals (
                manual_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                device_name TEXT NOT NULL,
                brand TEXT NOT NULL,
                category TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                ocr_page_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                warning_chunk_count INTEGER NOT NULL,
                toc_sections_json TEXT NOT NULL,
                profile_text TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE chunks (
                idx INTEGER PRIMARY KEY,
                chunk_id TEXT UNIQUE NOT NULL,
                manual_id TEXT NOT NULL,
                device_name TEXT NOT NULL,
                page INTEGER NOT NULL,
                section TEXT NOT NULL,
                text TEXT NOT NULL,
                has_warning INTEGER NOT NULL,
                extraction_method TEXT NOT NULL
            )
            """
        )
        cur.execute("CREATE INDEX idx_chunks_manual_id ON chunks(manual_id)")

        for m in manuals_meta:
            cur.execute(
                """
                INSERT INTO manuals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    m["manual_id"],
                    m["filename"],
                    m["device_name"],
                    m["brand"],
                    m["category"],
                    m["page_count"],
                    m["ocr_page_count"],
                    m["chunk_count"],
                    m["warning_chunk_count"],
                    json.dumps(m["toc_sections"], ensure_ascii=False),
                    m["profile_text"],
                ),
            )

        for idx, ch in enumerate(chunks):
            cur.execute(
                """
                INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    idx,
                    ch.chunk_id,
                    ch.manual_id,
                    ch.device_name,
                    ch.page,
                    ch.section,
                    ch.text,
                    1 if ch.has_warning else 0,
                    ch.extraction_method,
                ),
            )
        conn.commit()
    finally:
        conn.close()

    vec_path = INDEX_DIR / "chunk_vectors.npy"
    np.save(str(vec_path), chunk_vectors.astype(np.float32))

    profile_ids = list(profile_vectors.keys())
    profile_mat = np.vstack([profile_vectors[mid] for mid in profile_ids]).astype(np.float32)
    profile_vec_path = INDEX_DIR / "profile_vectors.npy"
    np.save(str(profile_vec_path), profile_mat)
    (INDEX_DIR / "profile_ids.json").write_text(json.dumps(profile_ids, indent=2), encoding="utf-8")

    # Compute storage sizes and corpus stats for Essay Section 1 & Slide 11
    disk_bytes = sum(
        p.stat().st_size
        for p in [db_path, vec_path, profile_vec_path, INDEX_DIR / "profile_ids.json"]
        if p.exists()
    )
    avg_chars = round(sum(len(c.text) for c in chunks) / max(1, len(chunks)), 1)
    stats = {
        "embed_model": EMBED_MODEL,
        "vector_dim": int(chunk_vectors.shape[1]) if chunk_vectors.ndim == 2 else 0,
        "manual_count": len(manuals_meta),
        "total_pages": sum(m["page_count"] for m in manuals_meta),
        "total_ocr_pages": sum(m["ocr_page_count"] for m in manuals_meta),
        "total_chunks": len(chunks),
        "total_warning_chunks": sum(1 for c in chunks if c.has_warning),
        "avg_chunk_chars": avg_chars,
        "index_disk_bytes": disk_bytes,
        "index_disk_mb": round(disk_bytes / (1024 * 1024), 3),
        "manuals": manuals_meta,
    }
    (INDEX_DIR / "corpus_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def run_ingestion(force_reextract: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    manuals = get_active_manuals()
    ollama = OllamaClient()

    all_chunks: List[ChunkRecord] = []
    manuals_meta: List[Dict[str, Any]] = []
    profile_texts: Dict[str, str] = {}

    for spec in manuals:
        if not spec.pdf_path.exists():
            raise FileNotFoundError(f"Manual PDF missing: {spec.pdf_path}")
        print(f"[Ingest] Processing {spec.manual_id} ({spec.filename})...")
        extracted = extract_manual(spec, force_reextract=force_reextract)
        chunks = chunk_manual(spec, extracted)
        warn_chunks = sum(1 for c in chunks if c.has_warning)
        print(
            f"  -> pages={extracted['page_count']} (native={extracted['native_page_count']}, "
            f"ocr={extracted['ocr_page_count']}), chunks={len(chunks)}, warning_chunks={warn_chunks}"
        )
        all_chunks.extend(chunks)
        toc_preview = extracted["toc_sections"][:25]
        rich_profile = (
            spec.profile_text()
            + " Manual sections: "
            + "; ".join(toc_preview)
        )
        profile_texts[spec.manual_id] = rich_profile
        manuals_meta.append(
            {
                "manual_id": spec.manual_id,
                "filename": spec.filename,
                "device_name": spec.device_name,
                "brand": spec.brand,
                "category": spec.category,
                "page_count": extracted["page_count"],
                "ocr_page_count": extracted["ocr_page_count"],
                "native_page_count": extracted["native_page_count"],
                "chunk_count": len(chunks),
                "warning_chunk_count": warn_chunks,
                "toc_sections": extracted["toc_sections"],
                "profile_text": rich_profile,
            }
        )

    print(f"[Embed] Embedding {len(all_chunks)} chunks + {len(manuals)} manual profiles with {EMBED_MODEL}...")
    t_emb = time.perf_counter()
    chunk_vecs = ollama.embed([c.embed_text for c in all_chunks], model=EMBED_MODEL)
    prof_ids = list(profile_texts.keys())
    prof_vecs_mat = ollama.embed([profile_texts[mid] for mid in prof_ids], model=EMBED_MODEL)
    profile_vectors = {mid: prof_vecs_mat[i] for i, mid in enumerate(prof_ids)}
    embed_s = round(time.perf_counter() - t_emb, 2)

    stats = save_index(manuals_meta, all_chunks, chunk_vecs, profile_vectors)
    stats["embed_seconds"] = embed_s
    stats["total_ingest_seconds"] = round(time.perf_counter() - t0, 2)
    (INDEX_DIR / "corpus_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[Done] Indexed {stats['manual_count']} manuals, {stats['total_chunks']} chunks "
        f"(dim={stats['vector_dim']}, disk={stats['index_disk_mb']} MB) in {stats['total_ingest_seconds']}s."
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDF repair manuals into local index.")
    parser.add_argument("--force", action="store_true", help="Force re-extraction & OCR ignoring cache.")
    args = parser.parse_args()
    run_ingestion(force_reextract=args.force)

"""Offline macOS Apple Vision OCR wrapper with one-time Swift binary compilation."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

import pymupdf

from src.config import BIN_DIR, OCR_DPI

SWIFT_SOURCE = Path(__file__).resolve().parent / "vision_ocr.swift"
OCR_BINARY = BIN_DIR / "vision_ocr"


def ensure_ocr_binary() -> Path:
    """Compile the tiny offline macOS Vision OCR helper binary if missing or outdated."""
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    if OCR_BINARY.exists() and OCR_BINARY.stat().st_mtime >= SWIFT_SOURCE.stat().st_mtime:
        return OCR_BINARY

    cmd = [
        "swiftc",
        "-O",
        str(SWIFT_SOURCE),
        "-o",
        str(OCR_BINARY),
        "-framework",
        "Vision",
        "-framework",
        "AppKit",
        "-framework",
        "Foundation",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile Apple Vision OCR helper:\n{res.stderr}")
    return OCR_BINARY


def ocr_pdf_pages(pdf_path: Path, page_numbers: List[int], dpi: int = OCR_DPI) -> Dict[int, str]:
    """Render specified 1-based PDF pages to PNG and run offline Apple Vision OCR in batch."""
    if not page_numbers:
        return {}

    binary = ensure_ocr_binary()
    results: Dict[int, str] = {}

    with tempfile.TemporaryDirectory(prefix="repair_ocr_") as tmp_dir:
        tmp = Path(tmp_dir)
        path_to_page: Dict[str, int] = {}
        image_paths: List[str] = []

        doc = pymupdf.open(str(pdf_path))
        try:
            scale = dpi / 72.0
            mat = pymupdf.Matrix(scale, scale)
            for pno in page_numbers:
                page = doc.load_page(pno - 1)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                out_png = tmp / f"page_{pno:04d}.png"
                pix.save(str(out_png))
                path_str = str(out_png)
                path_to_page[path_str] = pno
                image_paths.append(path_str)
        finally:
            doc.close()

        # Process in chunks of 16 pages to keep memory bounded and progress smooth
        batch_size = 16
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i : i + batch_size]
            proc = subprocess.run(
                [str(binary), *batch],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Vision OCR failed: {proc.stderr}")
            parsed = json.loads(proc.stdout)
            for img_path, text in parsed.items():
                pno = path_to_page[img_path]
                results[pno] = text

    return results

# Multi-Device Offline Repair Assistant (Showcase Challenge 1)

100% offline multimodal repair-assistance system built with **Python + FastAPI + Ollama (`qwen3.5:9b` & `qwen3-embedding:0.6b`)** following the shared REST / JSON Schema contract (`schemas/assist_request.schema.json`, `schemas/assist_response.schema.json`).

## Quick Start

### 1. Setup Environment & Local Models
```bash
/opt/homebrew/bin/python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
ollama pull qwen3-embedding:0.6b
# Assumes qwen3.5:9b is already installed in Ollama
```

### 2. Ingest Manuals (Layout-Sorted PDF + Automatic Offline Apple Vision OCR Fallback)
```bash
.venv/bin/python -m src.ingest
# Force full re-extraction & OCR ignoring cache:
.venv/bin/python -m src.ingest --force
```
- Outputs cached page JSON to `data/extracted/`, local SQLite + NumPy vector index to `data/index/`, and corpus metrics to `data/index/corpus_stats.json`.
- Active manuals can be filtered at runtime via `ACTIVE_MANUALS` (e.g., `ACTIVE_MANUALS=kitchenaid-mixer,mac-mini-m1-2020,xbox-series-x,scarlett-solo-4g`) or toggled with `enabled=False` in `src/config.py`.

### 3. Run FastAPI Server + Debugging Web UI (Localhost or LAN)
```bash
# Local demonstration (default):
.venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000

# Later LAN pilot integration (Mobile / Unity / MCP):
.venv/bin/uvicorn src.api:app --host 0.0.0.0 --port 8000
```
Open **http://127.0.0.1:8000/** in your browser.

### 4. Endpoints
- `POST /api/v1/assist` — Strict contract endpoint (`{inquiry, image_base64}` → `{status, answer, sources}`), returns `X-Trace-Id` header for diagnostics.
- `GET /api/v1/manuals` — Registered manuals and chunk/page counts.
- `GET /api/v1/traces/{trace_id}` — Full pipeline trace (VLM JSON, routing scores, agentic query rewrites, retrieved chunks, stage timings).
- `GET /api/v1/health` — Offline model & index readiness check.

### 5. Run Contract Tests
```bash
.venv/bin/pytest -v
```

### 6. Run Offline Batch Evaluation & Essay Ablations
1. Put your real device photos into `data/eval_cases/photos/`.
2. Copy `data/eval_cases/cases.example.json` to `data/eval_cases/cases.json` and adjust filenames/inquiries.
3. Run evaluations (outputs JSON + Markdown tables into `data/eval_cases/reports/`):
```bash
# Baseline (think=false everywhere, 1024px default, agentic ON):
.venv/bin/python eval.py --cases data/eval_cases/cases.json --tag baseline_think_off_1024

# Ablation: thinking enabled on LLM synthesis:
.venv/bin/python eval.py --cases data/eval_cases/cases.json --think-llm --tag think_llm_on

# Ablation: lower image resolution (512px):
.venv/bin/python eval.py --cases data/eval_cases/cases.json --max-dim 512 --tag dim_512

# Ablation: without agentic query refinement:
.venv/bin/python eval.py --cases data/eval_cases/cases.json --no-agentic --tag no_agentic
```

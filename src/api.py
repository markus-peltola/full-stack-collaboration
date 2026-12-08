"""FastAPI backend serving the strict shared REST/JSON contract + local debugging Web UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.config import (
    EMBED_MODEL,
    IMAGE_MAX_DIM,
    LLM_MODEL,
    THINK_AGENT,
    THINK_LLM,
    THINK_VLM,
    VLM_MODEL,
    WEB_DIR,
)
from src.pipeline import PipelineOptions, RepairAssistantPipeline
from src.schemas import AssistRequest, AssistResponse

pipeline = RepairAssistantPipeline()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        pipeline.ensure_ready()
    except FileNotFoundError:
        # Allow app startup even before ingest so /api/v1/health can report index missing
        pass
    yield


app = FastAPI(
    title="Multi-Device Offline Repair Assistant",
    version="1.0.0",
    description="Showcase Challenge 1 — Offline multimodal repair assistant following shared JSON schema contract.",
    lifespan=lifespan,
)

# LAN-ready CORS so mobile/Unity/MCP pilot clients or local browsers work seamlessly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Trace-Id"],
)


@app.middleware("http")
async def disable_ui_caching(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


def _parse_bool_header(val: Optional[str], default: bool) -> bool:
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@app.get("/api/v1/health")
def health() -> Dict[str, Any]:
    ollama_status = pipeline.ollama.health()
    installed = ollama_status.get("models", [])
    has_vlm = any(m == VLM_MODEL or m.startswith(f"{VLM_MODEL}:") for m in installed)
    has_llm = any(m == LLM_MODEL or m.startswith(f"{LLM_MODEL}:") for m in installed)
    has_embed = any(m == EMBED_MODEL or m.startswith(f"{EMBED_MODEL}:") for m in installed)
    ready = bool(ollama_status["reachable"] and pipeline.index.loaded and has_vlm and has_llm and has_embed)

    return {
        "status": "ok" if ready else "degraded",
        "offline_ready": ready,
        "ollama": {
            "reachable": ollama_status["reachable"],
            "vlm_model": VLM_MODEL,
            "vlm_installed": has_vlm,
            "llm_model": LLM_MODEL,
            "llm_installed": has_llm,
            "embed_model": EMBED_MODEL,
            "embed_installed": has_embed,
        },
        "index_loaded": pipeline.index.loaded,
        "manual_count": len(pipeline.index.manuals),
        "chunk_count": len(pipeline.index.chunks),
        "corpus_stats": pipeline.index.corpus_stats,
    }


@app.get("/api/v1/manuals")
def list_manuals() -> Dict[str, Any]:
    if not pipeline.index.loaded:
        try:
            pipeline.ensure_ready()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"manuals": pipeline.index.list_manuals_public()}


@app.post("/api/v1/assist", response_model=AssistResponse)
def assist(
    req: AssistRequest,
    response: Response,
    x_think_vlm: Optional[str] = Header(default=None),
    x_think_agent: Optional[str] = Header(default=None),
    x_think_llm: Optional[str] = Header(default=None),
    x_enable_agentic: Optional[str] = Header(default=None),
    x_image_max_dim: Optional[str] = Header(default=None),
) -> AssistResponse:
    """Strict shared contract endpoint (POST /api/v1/assist).

    Returns ONLY {status, answer, sources} per schemas/assist_response.schema.json.
    Sets X-Trace-Id header so the local Web UI can fetch full pipeline diagnostics.
    """
    if not pipeline.index.loaded:
        try:
            pipeline.ensure_ready()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    max_dim = IMAGE_MAX_DIM
    if x_image_max_dim and x_image_max_dim.strip().isdigit():
        max_dim = max(256, min(1536, int(x_image_max_dim.strip())))

    opts = PipelineOptions(
        think_vlm=_parse_bool_header(x_think_vlm, THINK_VLM),
        think_agent=_parse_bool_header(x_think_agent, THINK_AGENT),
        think_llm=_parse_bool_header(x_think_llm, THINK_LLM),
        enable_agentic=_parse_bool_header(x_enable_agentic, True),
        image_max_dim=max_dim,
    )

    try:
        result, trace_id, _ = pipeline.run(
            inquiry=req.inquiry,
            image_base64=req.image_base64,
            options=opts,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}") from exc

    response.headers["X-Trace-Id"] = trace_id
    return result


@app.get("/api/v1/traces")
def list_traces(limit: int = 25) -> Dict[str, Any]:
    return {"traces": pipeline.traces.list_recent(limit=limit)}


@app.get("/api/v1/traces/{trace_id}")
def get_trace(trace_id: str) -> Dict[str, Any]:
    trace = pipeline.traces.get(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
    return trace


# Mount static debugging Web UI
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    index_html = WEB_DIR / "index.html"
    if not index_html.exists():
        raise HTTPException(status_code=404, detail="Web UI not found.")
    return FileResponse(str(index_html))

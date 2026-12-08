"""Thin local HTTP client for Ollama (chat with vision/think control, embeddings, health)."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np

from src.config import EMBED_MODEL, OLLAMA_BASE_URL

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class OllamaClient:
    def __init__(self, base_url: str = OLLAMA_BASE_URL, timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def list_models(self) -> List[str]:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
        return [m.get("name", "") for m in data.get("models", [])]

    def health(self) -> Dict[str, Any]:
        try:
            models = self.list_models()
            return {"reachable": True, "models": models}
        except Exception as exc:
            return {"reachable": False, "error": str(exc), "models": []}

    def embed(self, texts: List[str], model: str = EMBED_MODEL) -> np.ndarray:
        """Embed a batch of texts and return L2-normalized float32 matrix [N, D]."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        all_vecs: List[List[float]] = []
        batch_size = 32
        with httpx.Client(timeout=self.timeout) as client:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": model, "input": batch, "keep_alive": "15m"},
                )
                resp.raise_for_status()
                data = resp.json()
                vecs = data.get("embeddings")
                if not vecs or len(vecs) != len(batch):
                    raise RuntimeError(f"Unexpected Ollama embed response for batch {i}")
                all_vecs.extend(vecs)

        arr = np.asarray(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        *,
        think: bool = False,
        temperature: float = 0.1,
        num_predict: int = 1024,
        json_mode: bool = False,
    ) -> Tuple[str, Dict[str, Any]]:
        """Call Ollama /api/chat with explicit think control and return (content, meta)."""
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": think,
            "keep_alive": "15m",
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }
        if json_mode:
            payload["format"] = "json"

        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        msg = data.get("message", {})
        content = (msg.get("content") or "").strip()
        thinking_text = (msg.get("thinking") or "").strip()

        meta = {
            "model": model,
            "think": think,
            "elapsed_ms": elapsed_ms,
            "prompt_eval_count": data.get("prompt_eval_count"),
            "eval_count": data.get("eval_count"),
            "thinking_chars": len(thinking_text),
        }
        return content, meta


def parse_json_object(text: str) -> Dict[str, Any]:
    """Robustly extract the first valid JSON object from model output."""
    cleaned = text.strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    match = JSON_FENCE_RE.search(cleaned)
    if match:
        try:
            obj = json.loads(match.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    raise ValueError(f"Could not parse JSON object from output: {cleaned[:300]}")

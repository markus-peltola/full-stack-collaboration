const dropzone = document.getElementById("dropzone");
const photoInput = document.getElementById("photo-input");
const photoPreview = document.getElementById("photo-preview");
const dropPlaceholder = document.getElementById("dropzone-placeholder");
const inquiryInput = document.getElementById("inquiry-input");
const assistForm = document.getElementById("assist-form");
const submitBtn = document.getElementById("submit-btn");
const clearBtn = document.getElementById("clear-btn");

const healthPill = document.getElementById("health-pill");
const corpusPill = document.getElementById("corpus-pill");
const manualsList = document.getElementById("manuals-list");
const manualCount = document.getElementById("manual-count");

const emptyState = document.getElementById("empty-state");
const loadingState = document.getElementById("loading-state");
const loadingElapsed = document.getElementById("loading-elapsed");
const errorState = document.getElementById("error-state");
const resultPanel = document.getElementById("result-panel");
const statusBadge = document.getElementById("status-badge");
const answerBox = document.getElementById("answer-box");
const sourceCount = document.getElementById("source-count");
const sourcesList = document.getElementById("sources-list");

const diagnosticsCard = document.getElementById("diagnostics-card");
const traceIdLabel = document.getElementById("trace-id-label");
const timingsBar = document.getElementById("timings-bar");

let selectedImageDataUrl = null;
let loadingTimerId = null;

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatAnswerHtml(text) {
  let html = escapeHtml(text);
  // Highlight inline citations [1], [2], etc.
  html = html.replace(/\[(\d+)\]/g, '<span class="cite-tag">[$1]</span>');
  // Bold markdown **...**
  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  return html;
}

async function loadHealthAndManuals() {
  try {
    const [healthRes, manualsRes] = await Promise.all([
      fetch("/api/v1/health"),
      fetch("/api/v1/manuals"),
    ]);
    if (healthRes.ok) {
      const h = await healthRes.json();
      if (h.offline_ready) {
        healthPill.textContent = `Offline Ready · ${h.ollama.vlm_model} + ${h.ollama.embed_model}`;
        healthPill.className = "pill pill-ok";
      } else {
        healthPill.textContent = "Degraded — Check Ollama / Index";
        healthPill.className = "pill pill-warn";
      }
      corpusPill.textContent = `${h.manual_count} manuals · ${h.chunk_count} chunks`;
      corpusPill.className = "pill pill-ok";
    }
    if (manualsRes.ok) {
      const data = await manualsRes.json();
      const manuals = data.manuals || [];
      manualCount.textContent = manuals.length;
      manualsList.innerHTML = manuals
        .map(
          (m) => `
          <div class="manual-chip">
            <div>
              <strong>${escapeHtml(m.device_name)}</strong>
              <div class="meta mono">${escapeHtml(m.manual_id)}</div>
            </div>
            <div class="meta">${m.page_count}p · ${m.chunk_count} chunks${m.ocr_page_count ? ` · ${m.ocr_page_count} OCR` : ""}</div>
          </div>`
        )
        .join("");
    }
  } catch (err) {
    healthPill.textContent = "Backend unreachable";
    healthPill.className = "pill pill-warn";
  }
}

function handleFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (ev) => {
    selectedImageDataUrl = ev.target.result;
    photoPreview.src = selectedImageDataUrl;
    photoPreview.classList.remove("hidden");
    dropPlaceholder.classList.add("hidden");
  };
  reader.readAsDataURL(file);
}

dropzone.addEventListener("click", () => photoInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    photoInput.click();
  }
});
photoInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
document.addEventListener("paste", (e) => {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type && item.type.startsWith("image/")) {
      const file = item.getAsFile();
      if (file) {
        handleFile(file);
        break;
      }
    }
  }
});
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    handleFile(e.dataTransfer.files[0]);
  }
});

clearBtn.addEventListener("click", () => {
  selectedImageDataUrl = null;
  photoInput.value = "";
  photoPreview.src = "";
  photoPreview.classList.add("hidden");
  dropPlaceholder.classList.remove("hidden");
  inquiryInput.value = "";
  resultPanel.classList.add("hidden");
  errorState.classList.add("hidden");
  diagnosticsCard.classList.add("hidden");
  statusBadge.classList.add("hidden");
  emptyState.classList.remove("hidden");
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

function renderResponse(data) {
  statusBadge.textContent = data.status;
  statusBadge.className = `status-badge status-${data.status}`;
  statusBadge.classList.remove("hidden");

  answerBox.innerHTML = formatAnswerHtml(data.answer);
  const sources = data.sources || [];
  sourceCount.textContent = sources.length;

  if (sources.length === 0) {
    sourcesList.innerHTML = '<div class="hint">No cited sources (explicit uncertainty / clarification requested).</div>';
  } else {
    sourcesList.innerHTML = sources
      .map(
        (s, idx) => `
        <div class="source-card">
          <div class="source-head">
            <span class="cite-tag">[${idx + 1}]</span>
            <strong class="mono">${escapeHtml(s.manual_id)}</strong>
            <span>PDF Page ${s.page}</span>
            <span class="hint">· ${escapeHtml(s.section)}</span>
          </div>
          <p class="source-excerpt">${escapeHtml(s.excerpt)}</p>
        </div>`
      )
      .join("");
  }

  resultPanel.classList.remove("hidden");
}

function formatDuration(ms) {
  if (ms == null || ms === "") return "—";
  const value = Number(ms);
  if (!Number.isFinite(value)) return "—";
  if (value > 1000) return `${(value / 1000).toFixed(2)} s`;
  return `${Math.round(value * 10) / 10} ms`;
}

function renderTrace(trace, rawContractResponse) {
  diagnosticsCard.classList.remove("hidden");
  traceIdLabel.textContent = `trace_id: ${trace.trace_id}`;

  const t = trace.timings_ms || {};
  const timingCards = [
    ["Image Prep", t.image_prep_ms],
    ["VLM", t.vlm_ms],
    ["Routing", t.routing_ms],
    ["Retrieval", t.retrieval_ms],
    ["Agentic", t.agentic_ms],
    ["LLM", t.llm_ms],
    ["Total", t.total_ms],
  ];
  timingsBar.innerHTML = timingCards
    .map(
      ([label, val]) => `
      <div class="timing-box">
        <div class="timing-label">${label}</div>
        <div class="timing-val">${formatDuration(val)}</div>
      </div>`
    )
    .join("");

  // Tab 1: VLM JSON
  document.getElementById("tab-vlm").innerHTML = `
    <p class="hint">Image processed: ${JSON.stringify(trace.image_meta?.original_size)} → ${JSON.stringify(trace.image_meta?.processed_size)} (${escapeHtml(trace.image_meta?.original_format || "")})</p>
    <pre class="code-block">${escapeHtml(JSON.stringify(trace.vlm?.parsed || {}, null, 2))}</pre>
  `;

  // Tab 2: Manual Routing
  const r = trace.routing || {};
  const cands = r.candidates || [];
  const routeSummary = r.selected_manual_id
    ? `Selected: <strong class="mono">${escapeHtml(r.selected_manual_id)}</strong> (confidence: ${r.confidence}, margin vs #2: ${r.margin})`
    : `<strong>Uncertain / Abstained:</strong> ${escapeHtml(r.ambiguous_reason || "unknown")}`;
  document.getElementById("tab-routing").innerHTML = `
    <div class="agentic-banner">${routeSummary}</div>
    ${cands
      .map((c) => {
        const pct = Math.max(0, Math.min(100, Math.round(c.score * 100)));
        const isSel = c.manual_id === r.selected_manual_id;
        return `
          <div class="route-row">
            <div class="route-row-head">
              <span><strong>${escapeHtml(c.device_name)}</strong> <span class="mono hint">(${escapeHtml(c.manual_id)})</span></span>
              <span class="mono">${c.score.toFixed(3)} <span class="hint">(vis=${c.visual_sim}, lex=${c.lexical_score}${c.vlm_catalog_match ? ", vlm=✓" : ""})</span></span>
            </div>
            <div class="bar-track"><div class="bar-fill ${isSel ? "selected" : ""}" style="width:${pct}%"></div></div>
          </div>`;
      })
      .join("")}
  `;

  // Tab 3: Retrieval & Agentic Loop
  const ret = trace.retrieval || {};
  const ag = trace.agentic || {};
  const iters = ag.iterations || [];
  let agHtml = "";
  if (!ret.manual_id) {
    agHtml = `<div class="agentic-banner">Retrieval skipped — routing uncertainty gate returned <code>needs_clarification</code>.</div>`;
  } else {
    const audit = trace.citation_audit || {};
    const auditParts = [];
    if (audit.invalid_citations_stripped?.length) {
      auditParts.push(`stripped invalid [${audit.invalid_citations_stripped.join(", ")}]`);
    }
    if (audit.fallback_attached) {
      auditParts.push("fallback citation attached");
    }
    agHtml = `
      <div class="agentic-banner">
        <div><strong>Scoped Manual:</strong> <span class="mono">${escapeHtml(ret.manual_id)}</span></div>
        <div><strong>Initial Query:</strong> ${escapeHtml(ret.initial_query || "")}</div>
        <div><strong>Top Dense Sim (before → final):</strong> ${ret.top_dense_sim_before ?? "—"} → ${ret.top_dense_sim_final ?? "—"}</div>
        <div><strong>Agentic Rewrite Triggered:</strong> ${ag.triggered_rewrite ? "YES" : "NO"}</div>
        ${ret.safety_chunk_injected ? `<div><strong>Safety Context Injected:</strong> YES</div>` : ""}
        ${auditParts.length ? `<div><strong>Citation Verifier:</strong> ${escapeHtml(auditParts.join(" · "))}</div>` : ""}
        ${iters
          .map(
            (it) => `
            <div style="margin-top:6px;padding-top:6px;border-top:1px solid var(--border)">
              Attempt #${it.attempt}: sufficient=<strong>${it.check?.sufficient}</strong> · mismatch=${it.check?.device_mismatch} · reason: ${escapeHtml(it.check?.reason || "")}
              ${it.rewritten_query ? `<br/><strong>Rewritten Query:</strong> ${escapeHtml(it.rewritten_query)} (sim after: ${it.top_dense_sim_after})` : ""}
            </div>`
          )
          .join("")}
      </div>
    `;
    const chunks = ret.final_chunks || [];
    agHtml += `
      <table class="chunks-table">
        <thead>
          <tr><th>#</th><th>Page</th><th>Section</th><th>Dense</th><th>BM25</th><th>Warn</th><th>Snippet</th></tr>
        </thead>
        <tbody>
          ${chunks
            .map(
              (c, i) => `
              <tr>
                <td>[${i + 1}]</td>
                <td>${c.page}</td>
                <td>${escapeHtml(c.section)}${c.injected_safety ? '<span class="safety-badge">Safety</span>' : ""}</td>
                <td class="mono">${c.injected_safety ? "—" : c.dense_score}</td>
                <td class="mono">${c.injected_safety ? "—" : c.bm25_score}</td>
                <td>${c.has_warning ? "⚠️" : "—"}</td>
                <td>${escapeHtml((c.text || "").slice(0, 220))}…</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;
  }
  document.getElementById("tab-agentic").innerHTML = agHtml;

  // Tab 4: Raw Contract JSON
  document.getElementById("tab-contract").innerHTML = `
    <p class="hint">Strict payload returned by POST /api/v1/assist (validated against assist_response.schema.json):</p>
    <pre class="code-block">${escapeHtml(JSON.stringify(rawContractResponse, null, 2))}</pre>
  `;
}

assistForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  errorState.classList.add("hidden");

  if (!selectedImageDataUrl) {
    errorState.textContent = "Please upload or drop a device photo first.";
    errorState.classList.remove("hidden");
    return;
  }
  const inquiry = inquiryInput.value.trim();
  if (!inquiry) {
    errorState.textContent = "Please enter a short inquiry.";
    errorState.classList.remove("hidden");
    return;
  }

  emptyState.classList.add("hidden");
  resultPanel.classList.add("hidden");
  diagnosticsCard.classList.add("hidden");
  statusBadge.classList.add("hidden");
  loadingState.classList.remove("hidden");
  submitBtn.disabled = true;

  const startedAt = performance.now();
  if (loadingElapsed) {
    loadingElapsed.textContent = "Elapsed: 0.0 s";
    clearInterval(loadingTimerId);
    loadingTimerId = setInterval(() => {
      const secs = (performance.now() - startedAt) / 1000;
      loadingElapsed.textContent = `Elapsed: ${secs.toFixed(1)} s`;
    }, 100);
  }

  try {
    const res = await fetch("/api/v1/assist", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Enable-Agentic": String(document.getElementById("opt-agentic").checked),
        "X-Think-Vlm": String(document.getElementById("opt-think-vlm").checked),
        "X-Think-Agent": String(document.getElementById("opt-think-agent").checked),
        "X-Think-Llm": String(document.getElementById("opt-think-llm").checked),
        "X-Image-Max-Dim": document.getElementById("opt-max-dim").value,
      },
      body: JSON.stringify({
        inquiry,
        image_base64: selectedImageDataUrl,
      }),
    });

    const body = await res.json();
    if (!res.ok) {
      throw new Error(body.detail || `HTTP ${res.status}`);
    }

    renderResponse(body);

    const traceId = res.headers.get("X-Trace-Id");
    if (traceId) {
      const traceRes = await fetch(`/api/v1/traces/${traceId}`);
      if (traceRes.ok) {
        const trace = await traceRes.json();
        renderTrace(trace, body);
      }
    }
  } catch (err) {
    errorState.textContent = `Request failed: ${err.message}`;
    errorState.classList.remove("hidden");
  } finally {
    clearInterval(loadingTimerId);
    loadingTimerId = null;
    if (loadingElapsed) loadingElapsed.textContent = "";
    loadingState.classList.add("hidden");
    submitBtn.disabled = false;
  }
});

loadHealthAndManuals();

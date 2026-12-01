/** Reusable Dark AI UI components. */
const Components = (() => {
  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, isError = false) {
    const stack = document.getElementById("toastStack");
    if (!stack) return;
    const el = document.createElement("div");
    el.className = `toast ${isError ? "error" : ""}`;
    el.textContent = message;
    stack.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 3400);
  }

  function sentimentBadge(sentiment) {
    const s = String(sentiment || "").toLowerCase();
    if (s === "positive") return `<span class="sentiment-badge badge-positive">● Positive</span>`;
    if (s === "negative") return `<span class="sentiment-badge badge-negative">● Negative</span>`;
    return `<span class="sentiment-badge badge-neutral">● Neutral</span>`;
  }

  function kpiCard(label, value, meta) {
    return `
      <div class="card kpi-card">
        <div class="kpi-label">${escapeHtml(label)}</div>
        <div class="kpi-value">${escapeHtml(value)}</div>
        <div class="kpi-meta">${escapeHtml(meta)}</div>
      </div>
    `;
  }

  function loadingBox(text = "Analyse neuronale en cours...") {
    return `
      <div class="loading-box">
        <div class="spinner"></div>
        <div style="font-weight:600;margin-bottom:0.25rem;">${escapeHtml(text)}</div>
        <p class="muted">Prétraitement linguistique, convolution 1D multi-échelles &amp; Bi-LSTM-Attention</p>
      </div>
    `;
  }

  function emptyBox(title, subtitle) {
    return `
      <div class="empty-box">
        <div style="font-weight:600;margin-bottom:0.25rem;">${escapeHtml(title)}</div>
        <p class="muted">${escapeHtml(subtitle)}</p>
      </div>
    `;
  }

  function errorBox(message) {
    return `
      <div class="error-box">
        <strong>Erreur d'inférence</strong>
        <p style="margin:0.35rem 0 0;font-size:0.86rem;">${escapeHtml(message)}</p>
      </div>
    `;
  }

  function renderResultCard(res, heading = null) {
    const sentClass =
      res.sentiment === "Positive"
        ? "is-positive"
        : res.sentiment === "Negative"
        ? "is-negative"
        : "is-neutral";

    const pPos = Number(res.probabilities?.positive ?? 0);
    const pNeg = Number(res.probabilities?.negative ?? 0);
    const pNeu = Number(res.probabilities?.neutral ?? 0);
    const comps = res.components || {};
    const maxAttn = Math.max(...(res.top_attention_tokens || []).map((t) => t.weight), 0.01);

    const attnHtml = (res.top_attention_tokens || []).length
      ? res.top_attention_tokens
          .map((t) => {
            const alpha = (0.12 + 0.45 * (t.weight / maxAttn)).toFixed(2);
            const oovTag = t.in_vocab ? "" : " (OOV)";
            return `<span class="attn-chip" style="background:rgba(139,92,246,${alpha});" title="Poids d'attention: ${t.weight}${oovTag}">${escapeHtml(
              t.token
            )} <strong>${(t.weight * 100).toFixed(1)}%</strong></span>`;
          })
          .join("")
      : `<span class="muted">Aucun token conservé après nettoyage.</span>`;

    const tfidfInfo =
      comps.tfidf_prob !== null && comps.tfidf_prob !== undefined
        ? `<span><strong>Neural V2:</strong> ${comps.neural_prob}%</span>
           <span><strong>TF-IDF:</strong> ${comps.tfidf_prob}%</span>
           <span><strong>Poids w:</strong> ${comps.ensemble_w}</span>`
        : `<span><strong>Score sigmoïde neural:</strong> ${comps.neural_prob}%</span>`;

    return `
      <div class="result-card ${sentClass}">
        ${
          heading
            ? `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.7rem;">
                 <span class="pill-purple">${escapeHtml(heading)}</span>
                 <span class="pill-cyan">${escapeHtml(res.domain)}</span>
               </div>`
            : ""
        }
        <div class="result-hero">
          <div>
            <div style="display:flex;align-items:center;gap:0.65rem;flex-wrap:wrap;">
              ${sentimentBadge(res.sentiment)}
              <span class="pill-cyan">${escapeHtml(res.regime_label)}</span>
            </div>
            <p class="muted" style="margin-top:0.4rem;">${escapeHtml(res.model_label)}</p>
          </div>
          <div style="text-align:right;">
            <div class="kpi-label">${res.is_borderline_neutral ? "Incertitude (max P)" : "Confiance"}</div>
            <div class="confidence-big">${Number(res.confidence).toFixed(2)}%</div>
          </div>
        </div>

        <div class="prob-list">
          <div>
            <div class="prob-row-top">
              <span style="color:#4ADE80;font-weight:600;">Positive</span>
              <span class="mono">${pPos.toFixed(2)}%</span>
            </div>
            <div class="prob-track"><div class="prob-fill fill-pos" style="width:${pPos}%"></div></div>
          </div>
          <div>
            <div class="prob-row-top">
              <span style="color:#FB7185;font-weight:600;">Negative</span>
              <span class="mono">${pNeg.toFixed(2)}%</span>
            </div>
            <div class="prob-track"><div class="prob-fill fill-neg" style="width:${pNeg}%"></div></div>
          </div>
          <div>
            <div class="prob-row-top">
              <span style="color:#FBBF24;font-weight:600;">Neutral (proximité seuil τ = ${res.threshold})</span>
              <span class="mono">${pNeu.toFixed(2)}%</span>
            </div>
            <div class="prob-track"><div class="prob-fill fill-neu" style="width:${pNeu}%"></div></div>
          </div>
        </div>

        <div class="meta-strip">
          ${tfidfInfo}
          <span><strong>Seuil τ:</strong> ${res.threshold}</span>
          <span><strong>Tokens:</strong> ${res.tokens_count} (OOV: ${res.oov_count})</span>
          <span><strong>Latence:</strong> ${res.latency_ms} ms</span>
        </div>

        <div style="margin-top:0.85rem;">
          <div class="field-label">Mots pondérés par l'Attention Bi-LSTM</div>
          <div class="attn-chips">${attnHtml}</div>
        </div>
      </div>
    `;
  }

  return {
    escapeHtml,
    showToast,
    sentimentBadge,
    kpiCard,
    loadingBox,
    emptyBox,
    errorBox,
    renderResultCard,
  };
})();

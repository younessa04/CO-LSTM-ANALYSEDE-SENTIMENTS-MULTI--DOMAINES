/** Main SPA controller for CO-LSTM Sentiment Intelligence (100% Sans Transformer). */
(() => {
  const PAGE_META = {
    dashboard: {
      title: "Dashboard",
      subtitle: "Vue globale des performances CO-LSTM (Séparé & 80k Concaténé — 100% Sans Transformer)",
    },
    analyzer: {
      title: "Sentiment Analyzer",
      subtitle: "Test en direct avec comparaison Modèle Séparé vs Modèle Concaténé (80k)",
    },
    performance: {
      title: "Model Performance",
      subtitle: "Métriques réelles complètes, matrices de confusion et graphiques officiels",
    },
    history: {
      title: "History",
      subtitle: "Journal persistant des analyses exécutées avec recherche et filtres",
    },
  };

  const state = {
    currentPage: "dashboard",
    status: null,
    examples: {},
    dashboard: null,
    metrics: null,
    history: [],
    settings: {
      theme: localStorage.getItem("colstm_theme") || "dark-neural",
      defaultVersion: localStorage.getItem("colstm_version") || "auto",
      neutralMargin: Number(localStorage.getItem("colstm_margin") ?? 5),
    },
    analyzer: {
      domain: "AIRLINE",
      mode: "compare", // "compare" | "separate" | "concat_80k"
      version: localStorage.getItem("colstm_version") || "auto",
      inputTab: "single", // "single" | "batch"
      text: "",
      batchText: "",
      isCustomText: false,
      resultHtml: "",
    },
    perf: {
      datasetFilter: "v2_tfidf", // "v2_tfidf" | "v2_only" | "v1"
      regimeFilter: "all", // "all" | "separate" | "concat_80k"
      cmTab: "v1_derived", // "v1_derived" | "live_batch"
      cmDomain: "AIRLINE",
      cmRegime: "separate",
      liveBatchResult: null,
    },
    historyFilters: { q: "", domain: "ALL", sentiment: "all", regime: "all" },
  };

  const { escapeHtml, showToast, sentimentBadge, kpiCard, loadingBox, emptyBox, errorBox, renderResultCard } =
    Components;

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
  }

  function updateSidebarAndTopbar(statusData) {
    state.status = statusData;
    const inv = statusData.inventory || {};
    const v2Full = inv.v2_full_ready || 0;
    const v1Ready = inv.v1_ready || 0;

    const pill = document.getElementById("topModelPill");
    const topText = document.getElementById("topModelStatusText");
    const sbDot = document.getElementById("sidebarStatusDot");
    const sbTitle = document.getElementById("sidebarEngineTitle");
    const sbDesc = document.getElementById("sidebarEngineDesc");
    const banner = document.getElementById("v2MissingBanner");

    if (v2Full > 0) {
      pill.classList.remove("warn");
      topText.textContent = `Prêt : CO-LSTM V2 + TF-IDF (${v2Full}/5 actifs)`;
      sbDot.className = "status-dot online";
      sbTitle.textContent = "CO-LSTM V2 + TF-IDF Actif";
      sbDesc.textContent = `${v2Full}/5 checkpoints V2+TF-IDF chargés (${inv.device}).`;
      banner.classList.add("hidden");
    } else if (v1Ready > 0) {
      pill.classList.add("warn");
      topText.textContent = `Inférence réelle : V1 (${v1Ready}/5) • V2 en attente`;
      sbDot.className = "status-dot online";
      sbTitle.textContent = "CO-LSTM V1 (Réel sur disque)";
      sbDesc.textContent = `${v1Ready}/5 modèles V1 chargés (${inv.device}). V2+TF-IDF prêt dès dépôt des poids.`;
      banner.classList.remove("hidden");
    } else {
      pill.classList.add("warn");
      topText.textContent = "Aucun checkpoint détecté";
      sbDot.className = "status-dot warn";
      sbTitle.textContent = "Aucun poids chargé";
      sbDesc.textContent = "Vérifiez resultas des modéles/notransformers/";
      banner.classList.remove("hidden");
    }
  }

  async function navigate(page) {
    state.currentPage = page;
    document.querySelectorAll(".nav-item").forEach((b) => {
      b.classList.toggle("active", b.dataset.page === page);
    });
    document.querySelectorAll(".page-view").forEach((s) => {
      s.classList.toggle("active", s.id === `page-${page}`);
    });
    const meta = PAGE_META[page] || PAGE_META.dashboard;
    document.getElementById("topPageTitle").textContent = meta.title;
    document.getElementById("topPageSubtitle").textContent = meta.subtitle;
    document.getElementById("sidebar").classList.remove("open");

    if (page === "dashboard") await renderDashboard();
    if (page === "analyzer") renderAnalyzer();
    if (page === "performance") await renderPerformance();
    if (page === "history") await renderHistory();
  }

  // ==================== PAGE 1: DASHBOARD ====================
  async function renderDashboard() {
    const el = document.getElementById("page-dashboard");
    el.innerHTML = loadingBox("Chargement des indicateurs réels du tableau de bord...");
    try {
      const data = await Api.getDashboard();
      state.dashboard = data;
      const k = data.kpis;
      document.getElementById("historyCountBadge").textContent = String(k.total_predictions_logged || 0);

      const recentRows = (data.recent_predictions || []).length
        ? data.recent_predictions
            .map(
              (r) => `
          <tr>
            <td class="text-clip" title="${escapeHtml(r.text)}">${escapeHtml(r.text)}</td>
            <td><span class="pill-cyan">${escapeHtml(r.domain)}</span></td>
            <td>${escapeHtml(r.regime_label)}</td>
            <td>${sentimentBadge(r.sentiment)}</td>
            <td class="mono">${Number(r.confidence).toFixed(2)}%</td>
            <td class="muted">${new Date(r.timestamp).toLocaleString("fr-FR")}</td>
          </tr>`
            )
            .join("")
        : `<tr><td colspan="6">${emptyBox(
            "Aucune prédiction enregistrée dans cette session",
            "Rendez-vous dans Sentiment Analyzer pour tester les modèles Séparé et 80k Concaténé en direct."
          )}</td></tr>`;

      el.innerHTML = `
        <div class="kpi-grid">
          ${kpiCard("Modèle Principal", k.model_name, "100% Sans Transformer • CNN + Bi-LSTM + Char-CNN")}
          ${kpiCard("Domaines Supportés", `${k.supported_domains} domaines`, "AIRLINE • GOP • IMDB • TECH_ENTITY (115 283 avis)")}
          ${kpiCard("Classes de Sentiment", k.sentiment_classes_label, "Positif / Négatif entraînés + bande d'incertitude τ")}
          ${kpiCard(
            "Accuracy Moyenne Réelle",
            `${k.v2_tfidf_separate_avg_accuracy ?? "—"}% (Séparé)`,
            `80k Concaténé : ${k.v2_tfidf_concat_avg_accuracy ?? "—"}% (+${k.gain_vs_original_80k ?? "—"} pts vs Original)`
          )}
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="card-header">
              <h2 class="card-title">Distribution des sentiments analysés (Historique live)</h2>
              <span class="pill-purple">${k.total_predictions_logged} analyses</span>
            </div>
            <div class="chart-box"><canvas id="chartDashDist"></canvas></div>
          </div>
          <div class="card">
            <div class="card-header">
              <h2 class="card-title">Comparaison par domaine — Article vs Original vs V1 vs V2+TF-IDF</h2>
              <span class="pill-cyan">Données CSV réelles</span>
            </div>
            <div class="chart-box"><canvas id="chartDashDomain"></canvas></div>
          </div>
        </div>

        <div class="card">
          <div class="card-header">
            <h2 class="card-title">Activité récente des prédictions</h2>
            <button class="btn-primary" id="dashGoAnalyzerBtn">⚡ Tester un exemple en direct</button>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Texte analysé</th>
                  <th>Domaine</th>
                  <th>Régime</th>
                  <th>Sentiment</th>
                  <th>Confiance</th>
                  <th>Horodatage</th>
                </tr>
              </thead>
              <tbody>${recentRows}</tbody>
            </table>
          </div>
        </div>
      `;

      document.getElementById("dashGoAnalyzerBtn")?.addEventListener("click", () => navigate("analyzer"));
      Charts.renderSentimentDoughnut("chartDashDist", data.sentiment_distribution_history);
      Charts.renderDomainComparisonBar("chartDashDomain", data.comparison);
    } catch (err) {
      el.innerHTML = errorBox(err.message);
    }
  }

  // ==================== PAGE 2: SENTIMENT ANALYZER ====================
  function renderAnalyzer() {
    const el = document.getElementById("page-analyzer");
    const examples = state.examples[state.analyzer.domain] || [];
    const chipsHtml = examples
      .map((ex, idx) => {
        const dotClass =
          ex.expected === "Positive" ? "dot-pos" : ex.expected === "Negative" ? "dot-neg" : "dot-mix";
        return `<button class="example-chip" data-ex-idx="${idx}" title="${escapeHtml(ex.text)}">
                  <span class="${dotClass}"></span>${escapeHtml(ex.label)}
                </button>`;
      })
      .join("");

    const defaultBatchSample =
      "Amazing crew and smooth boarding, best flight ever!\nWorst airline delay, lost my luggage and nobody helped.\nThe movie started slow, but the acting and ending were brilliant.\nNot recommended: buggy update, crashes nonstop.";

    if (!state.analyzer.text && !state.analyzer.isCustomText && examples[0]) {
      state.analyzer.text = examples[0].text;
    }
    const currentText = state.analyzer.text;
    const currentBatch = state.analyzer.batchText || defaultBatchSample;
    state.analyzer.batchText = currentBatch;

    const singleInputHtml = `
      <div class="field-group">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.2rem;">
          <label class="field-label" for="anText">Saisissez n'importe quel nouvel avis (en anglais — positif, négatif ou mixte)</label>
          <button class="btn-ghost-sm" id="anBlankBtn" type="button">✍ Nouveau texte vierge</button>
        </div>
        <textarea id="anText" class="input-textarea" placeholder="Écrivez ou collez ici n'importe quel avis (ex: Terrible service, delayed 3 hours and rude staff!)...">${escapeHtml(
          currentText
        )}</textarea>
        <div class="textarea-meta">
          <span id="anCharCounter">0 caractères • 0 mots</span>
          <span>Zone Neutre : ±${state.settings.neutralMargin}% autour de τ</span>
        </div>
      </div>

      <div class="action-bar">
        <button class="btn-primary" id="anSubmitBtn">⚡ Analyze Sentiment</button>
        <button class="btn-secondary" id="anClearBtn">✕ Clear</button>
      </div>

      <div class="examples-block">
        <div class="field-label">Exemples rapides (Positif / Négatif / Négation / Nuancé) — <span style="color:var(--accent-secondary);">${escapeHtml(
          state.analyzer.domain
        )}</span></div>
        <div class="chips-wrap" id="anExamplesWrap">${chipsHtml}</div>
      </div>
    `;

    const batchInputHtml = `
      <div class="field-group">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.2rem;flex-wrap:wrap;gap:0.4rem;">
          <label class="field-label" for="anBatchText">Tester plusieurs nouveaux avis (1 avis par ligne) ou importer .txt/.csv</label>
          <label class="btn-ghost-sm" style="cursor:pointer;">
            ↑ Importer .txt / .csv
            <input type="file" id="anBatchFile" accept=".txt,.csv" style="display:none;" />
          </label>
        </div>
        <textarea id="anBatchText" class="input-textarea" placeholder="Un avis par ligne...">${escapeHtml(
          currentBatch
        )}</textarea>
        <div class="textarea-meta">
          <span id="anBatchCounter">0 lignes</span>
          <span>Maximum 30 avis par lot en direct</span>
        </div>
      </div>

      <div class="action-bar">
        <button class="btn-primary" id="anBatchSubmitBtn">⚡ Analyser tous les avis</button>
        <button class="btn-secondary" id="anBatchClearBtn">✕ Clear</button>
      </div>
    `;

    el.innerHTML = `
      <div class="grid-analyzer">
        <div class="card">
          <div class="card-header">
            <h2 class="card-title">Espace d'analyse interactive</h2>
            <div class="tabs-bar">
              <button class="tab-btn ${state.analyzer.inputTab === "single" ? "active" : ""}" data-antab="single">Avis unique</button>
              <button class="tab-btn ${state.analyzer.inputTab === "batch" ? "active" : ""}" data-antab="batch">Lot / Nouveaux avis</button>
            </div>
          </div>

          <div class="form-grid">
            <div class="field-group" style="margin-bottom:0;">
              <label class="field-label" for="anDomain">Domaine cible</label>
              <select id="anDomain" class="input-select">
                ${["AIRLINE", "GOP", "IMDB", "TECH_ENTITY"]
                  .map(
                    (d) =>
                      `<option value="${d}" ${state.analyzer.domain === d ? "selected" : ""}>${d}</option>`
                  )
                  .join("")}
              </select>
            </div>

            <div class="field-group" style="margin-bottom:0;">
              <label class="field-label" for="anMode">Mode d'exécution</label>
              <select id="anMode" class="input-select">
                <option value="compare" ${state.analyzer.mode === "compare" ? "selected" : ""}>Comparer Séparé vs 80k</option>
                <option value="separate" ${state.analyzer.mode === "separate" ? "selected" : ""}>Modèle Séparé (Domaine)</option>
                <option value="concat_80k" ${state.analyzer.mode === "concat_80k" ? "selected" : ""}>Modèle Concaténé (80k)</option>
              </select>
            </div>

            <div class="field-group" style="margin-bottom:0;">
              <label class="field-label" for="anVersion">Architecture</label>
              <select id="anVersion" class="input-select">
                <option value="auto" ${state.analyzer.version === "auto" ? "selected" : ""}>Auto (V2+TF-IDF → V1)</option>
                <option value="v2_tfidf" ${state.analyzer.version === "v2_tfidf" ? "selected" : ""}>CO-LSTM V2 + TF-IDF</option>
                <option value="v1" ${state.analyzer.version === "v1" ? "selected" : ""}>CO-LSTM V1 (Sans Transformer)</option>
              </select>
            </div>
          </div>

          ${state.analyzer.inputTab === "single" ? singleInputHtml : batchInputHtml}
        </div>

        <div id="anResultArea">
          ${
            state.analyzer.resultHtml ||
            emptyBox(
              "Prêt pour tester n'importe quel avis",
              "Tapez librement votre propre avis (positif, négatif ou nuancé), ou passez à l'onglet « Lot / Nouveaux avis » pour tester plusieurs phrases à la fois."
            )
          }
        </div>
      </div>
    `;

    document.querySelectorAll("[data-antab]").forEach((b) =>
      b.addEventListener("click", () => {
        state.analyzer.inputTab = b.dataset.antab;
        renderAnalyzer();
      })
    );

    document.getElementById("anDomain").addEventListener("change", (e) => {
      state.analyzer.domain = e.target.value;
      if (!state.analyzer.isCustomText) {
        const list = state.examples[state.analyzer.domain] || [];
        if (list[0]) state.analyzer.text = list[0].text;
      }
      renderAnalyzer();
    });

    document.getElementById("anMode").addEventListener("change", (e) => {
      state.analyzer.mode = e.target.value;
    });

    document.getElementById("anVersion").addEventListener("change", (e) => {
      state.analyzer.version = e.target.value;
    });

    if (state.analyzer.inputTab === "single") {
      const textarea = document.getElementById("anText");
      const counter = document.getElementById("anCharCounter");
      const updateCounter = () => {
        const val = textarea.value;
        state.analyzer.text = val;
        const words = val.trim() ? val.trim().split(/\s+/).length : 0;
        counter.textContent = `${val.length} caractères • ${words} mots`;
      };
      updateCounter();
      textarea.addEventListener("input", () => {
        state.analyzer.isCustomText = textarea.value.trim().length > 0;
        updateCounter();
      });

      const clearToBlank = () => {
        textarea.value = "";
        state.analyzer.text = "";
        state.analyzer.isCustomText = true;
        state.analyzer.resultHtml = "";
        updateCounter();
        textarea.focus();
        document.getElementById("anResultArea").innerHTML = emptyBox(
          "Zone prête pour votre nouvel avis",
          "Écrivez ou collez n'importe quel texte en anglais (positif, négatif ou mixte) puis cliquez sur « Analyze Sentiment »."
        );
      };

      document.getElementById("anBlankBtn").addEventListener("click", clearToBlank);
      document.getElementById("anClearBtn").addEventListener("click", clearToBlank);

      document.querySelectorAll("#anExamplesWrap .example-chip").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.dataset.exIdx);
          const ex = (state.examples[state.analyzer.domain] || [])[idx];
          if (ex) {
            textarea.value = ex.text;
            state.analyzer.isCustomText = false;
            updateCounter();
            runAnalyzerPrediction();
          }
        });
      });

      document.getElementById("anSubmitBtn").addEventListener("click", runAnalyzerPrediction);
    } else {
      const bArea = document.getElementById("anBatchText");
      const bCount = document.getElementById("anBatchCounter");
      const updateBatchCount = () => {
        state.analyzer.batchText = bArea.value;
        const lines = bArea.value
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter(Boolean);
        bCount.textContent = `${lines.length} avis prêt(s)`;
      };
      updateBatchCount();
      bArea.addEventListener("input", updateBatchCount);

      document.getElementById("anBatchClearBtn").addEventListener("click", () => {
        bArea.value = "";
        state.analyzer.batchText = "";
        state.analyzer.resultHtml = "";
        updateBatchCount();
      });

      document.getElementById("anBatchFile").addEventListener("change", (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = () => {
          const rawText = String(reader.result || "").replace(/^\uFEFF/, "");
          const rawLines = rawText.split(/\r?\n/).filter((l) => l.trim().length > 0);
          let extracted = [];

          if (file.name.toLowerCase().endsWith(".csv") && rawLines.length > 1) {
            const parseCsvLine = (line) => {
              const cols = [];
              let cur = "", inQ = false;
              for (let i = 0; i < line.length; i++) {
                const ch = line[i];
                if (ch === '"') {
                  if (inQ && line[i + 1] === '"') { cur += '"'; i++; }
                  else inQ = !inQ;
                } else if (ch === "," && !inQ) {
                  cols.push(cur.trim()); cur = "";
                } else {
                  cur += ch;
                }
              }
              cols.push(cur.trim());
              return cols;
            };
            const header = parseCsvLine(rawLines[0]).map((h) => h.toLowerCase());
            const textIdx = header.findIndex((h) => ["text", "review", "avis", "comment"].includes(h));
            const domIdx = header.findIndex((h) => ["domain", "domaine"].includes(h));

            if (textIdx >= 0) {
              for (let i = 1; i < rawLines.length; i++) {
                const cols = parseCsvLine(rawLines[i]);
                const txt = cols[textIdx];
                if (!txt) continue;
                if (domIdx >= 0 && cols[domIdx] && cols[domIdx].toUpperCase() !== state.analyzer.domain) {
                  continue;
                }
                extracted.push(txt);
              }
            }
          }

          if (!extracted.length) {
            extracted = rawLines
              .map((l) => l.trim().replace(/^"(.*)"$/, "$1"))
              .filter((l) => l && !["text", "review", "avis"].includes(l.toLowerCase()));
          }

          extracted = extracted.slice(0, 30);
          bArea.value = extracted.join("\n");
          updateBatchCount();
          showToast(`${extracted.length} avis importés depuis ${file.name} (${state.analyzer.domain}).`);
        };
        reader.readAsText(file, "utf-8");
      });

      document.getElementById("anBatchSubmitBtn").addEventListener("click", runBatchAnalyzer);
    }
  }

  async function runBatchAnalyzer() {
    const lines = document
      .getElementById("anBatchText")
      .value.split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean)
      .slice(0, 30);
    const resArea = document.getElementById("anResultArea");
    const btn = document.getElementById("anBatchSubmitBtn");
    if (!lines.length) {
      resArea.innerHTML = errorBox("Saisissez au moins une ligne d'avis à analyser.");
      return;
    }

    const margin = state.settings.neutralMargin / 100.0;
    btn.disabled = true;
    resArea.innerHTML = loadingBox(`Analyse de ${lines.length} nouveaux avis en cours...`);

    try {
      const results = [];
      for (const txt of lines) {
        if (state.analyzer.mode === "compare") {
          const cmp = await Api.compareRegimes({
            text: txt,
            domain: state.analyzer.domain,
            version: state.analyzer.version,
            neutral_margin: margin,
            save_history: true,
          });
          results.push({ type: "compare", text: txt, sep: cmp.separate, c80: cmp.concat_80k });
        } else {
          const r = await Api.predict({
            text: txt,
            domain: state.analyzer.domain,
            regime: state.analyzer.mode,
            version: state.analyzer.version,
            neutral_margin: margin,
            save_history: true,
          });
          results.push({ type: "single", text: txt, res: r });
        }
      }

      const rowsHtml = results
        .map((row) => {
          if (row.type === "compare") {
            return `<tr>
              <td class="text-clip" title="${escapeHtml(row.text)}">${escapeHtml(row.text)}</td>
              <td>${sentimentBadge(row.sep.sentiment)} <span class="mono muted">${row.sep.probabilities.positive.toFixed(1)}%</span></td>
              <td>${sentimentBadge(row.c80.sentiment)} <span class="mono muted">${row.c80.probabilities.positive.toFixed(1)}%</span></td>
            </tr>`;
          }
          return `<tr>
            <td class="text-clip" title="${escapeHtml(row.text)}">${escapeHtml(row.text)}</td>
            <td colspan="2">${sentimentBadge(row.res.sentiment)} <span class="mono muted">${row.res.confidence.toFixed(2)}% (${escapeHtml(row.res.regime_label)})</span></td>
          </tr>`;
        })
        .join("");

      const html = `
        <div class="card">
          <div class="card-header">
            <h2 class="card-title">Résultats sur ${results.length} nouveaux avis (${escapeHtml(state.analyzer.domain)})</h2>
            <span class="pill-purple">${escapeHtml(state.analyzer.version === "auto" ? "V2 + TF-IDF" : state.analyzer.version)}</span>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Avis testé</th>
                  <th>${state.analyzer.mode === "compare" ? "Modèle Séparé (P+)" : "Résultat"}</th>
                  <th>${state.analyzer.mode === "compare" ? "Modèle 80k (P+)" : ""}</th>
                </tr>
              </thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        </div>
      `;
      state.analyzer.resultHtml = html;
      resArea.innerHTML = html;
      document.getElementById("historyCountBadge").textContent = String(
        (await Api.getHistory({ limit: 500 })).count
      );
    } catch (err) {
      resArea.innerHTML = errorBox(err.message);
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
    }
  }

  async function runAnalyzerPrediction() {
    const text = document.getElementById("anText").value.trim();
    const resArea = document.getElementById("anResultArea");
    const btn = document.getElementById("anSubmitBtn");
    if (!text) {
      resArea.innerHTML = errorBox("Veuillez saisir un texte avant de lancer l'analyse.");
      return;
    }

    const margin = state.settings.neutralMargin / 100.0;
    btn.disabled = true;
    resArea.innerHTML = loadingBox("Inférence PyTorch en cours...");

    try {
      let html = "";
      if (state.analyzer.mode === "compare") {
        const cmp = await Api.compareRegimes({
          text,
          domain: state.analyzer.domain,
          version: state.analyzer.version,
          neutral_margin: margin,
          save_history: true,
        });
        const agreePill = cmp.agreement
          ? `<span class="sentiment-badge badge-positive">✓ Accord Séparé / 80k</span>`
          : `<span class="sentiment-badge badge-neutral">≠ Divergence Séparé vs 80k</span>`;
        html = `
          <div class="compare-banner">
            <div>${agreePill} <span class="muted" style="margin-left:0.5rem;">Écart P(+) Séparé − 80k : <strong class="mono">${
              cmp.prob_delta_points >= 0 ? "+" : ""
            }${cmp.prob_delta_points} pts</strong></span></div>
            <span class="pill-cyan">Domaine : ${escapeHtml(cmp.domain)}</span>
          </div>
          <div class="compare-grid">
            ${renderResultCard(cmp.separate, "Modèle Séparé (Spécialisé)")}
            ${renderResultCard(cmp.concat_80k, "Modèle Concaténé (80k)")}
          </div>
        `;
      } else {
        const res = await Api.predict({
          text,
          domain: state.analyzer.domain,
          regime: state.analyzer.mode,
          version: state.analyzer.version,
          neutral_margin: margin,
          save_history: true,
        });
        html = renderResultCard(res, res.regime_label);
      }
      state.analyzer.resultHtml = html;
      resArea.innerHTML = html;
      const hist = await Api.getHistory({ limit: 1 });
      document.getElementById("historyCountBadge").textContent = String(
        (await Api.getHistory({ limit: 500 })).count
      );
      void hist;
    } catch (err) {
      resArea.innerHTML = errorBox(err.message);
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
    }
  }

  // ==================== PAGE 3: MODEL PERFORMANCE ====================
  async function renderPerformance() {
    const el = document.getElementById("page-performance");
    el.innerHTML = loadingBox("Chargement des métriques d'évaluation réelles...");
    try {
      if (!state.metrics) state.metrics = await Api.getMetrics();
      const m = state.metrics;

      const buildPerfTable = () => {
        if (state.perf.datasetFilter === "v1") {
          const rows = m.v1_results.filter(
            (r) => state.perf.regimeFilter === "all" || r.regime === state.perf.regimeFilter
          );
          return `
            <table class="data-table">
              <thead>
                <tr>
                  <th>Régime</th><th>Domaine</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1 (Positif)</th><th>F1 (Pondéré)</th><th>AUC-ROC</th><th>Seuil τ</th>
                </tr>
              </thead>
              <tbody>
                ${rows
                  .map(
                    (r) => `<tr>
                      <td>${r.regime === "concat_80k" ? "80k Concaténé" : "Séparé"}</td>
                      <td><span class="pill-cyan">${r.domain}</span></td>
                      <td class="mono"><strong>${r.accuracy.toFixed(2)}%</strong></td>
                      <td class="mono">${r.precision.toFixed(4)}</td>
                      <td class="mono">${r.recall.toFixed(4)}</td>
                      <td class="mono">${r.f1_positive.toFixed(4)}</td>
                      <td class="mono">${r.f1_weighted.toFixed(4)}</td>
                      <td class="mono">${r.auc_roc.toFixed(4)}</td>
                      <td class="mono">${r.threshold.toFixed(2)}</td>
                    </tr>`
                  )
                  .join("")}
              </tbody>
            </table>`;
        }
        const rows = m.v2_results.filter(
          (r) =>
            r.variant === state.perf.datasetFilter &&
            (state.perf.regimeFilter === "all" || r.regime === state.perf.regimeFilter)
        );
        return `
          <table class="data-table">
            <thead>
              <tr>
                <th>Régime</th><th>Domaine</th><th>Accuracy</th><th>Bal. Acc</th><th>F1-Macro</th><th>F1-Pondéré</th><th>MCC</th><th>AUC-ROC</th><th>PR-AUC</th><th>Seuil τ</th><th>Poids w</th>
              </tr>
            </thead>
            <tbody>
              ${rows
                .map(
                  (r) => `<tr>
                    <td>${r.regime === "concat_80k" ? "80k Concaténé" : "Séparé"}</td>
                    <td><span class="pill-cyan">${r.domain}</span></td>
                    <td class="mono"><strong>${r.accuracy.toFixed(2)}%</strong></td>
                    <td class="mono">${r.balanced_accuracy.toFixed(2)}%</td>
                    <td class="mono">${r.f1_macro.toFixed(4)}</td>
                    <td class="mono">${r.f1_weighted.toFixed(4)}</td>
                    <td class="mono">${r.mcc.toFixed(4)}</td>
                    <td class="mono">${r.auc_roc.toFixed(4)}</td>
                    <td class="mono">${r.pr_auc.toFixed(4)}</td>
                    <td class="mono">${r.threshold.toFixed(2)}</td>
                    <td class="mono">${r.ensemble_w ?? "1.00"}</td>
                  </tr>`
                )
                .join("")}
            </tbody>
          </table>`;
      };

      const renderConfusionPanel = () => {
        if (state.perf.cmTab === "v1_derived") {
          const item =
            m.v1_confusion_derived.find(
              (x) => x.domain === state.perf.cmDomain && x.regime === state.perf.cmRegime
            ) || m.v1_confusion_derived[0];
          const mat = item.matrix;
          return `
            <div style="display:flex;gap:0.75rem;flex-wrap:wrap;margin-bottom:0.8rem;">
              <select id="cmDomSel" class="input-select">
                ${m.domains
                  .map((d) => `<option value="${d}" ${state.perf.cmDomain === d ? "selected" : ""}>${d}</option>`)
                  .join("")}
              </select>
              <select id="cmRegSel" class="input-select">
                <option value="separate" ${state.perf.cmRegime === "separate" ? "selected" : ""}>Régime Séparé</option>
                <option value="concat_80k" ${state.perf.cmRegime === "concat_80k" ? "selected" : ""}>Régime 80k Concaténé</option>
              </select>
            </div>
            <p class="muted" style="margin-bottom:0.65rem;">
              Reconstruite algébriquement depuis les métriques réelles enregistrées de <code>results_notransformer.csv</code>
              (Acc: <strong>${item.accuracy}%</strong>, Precision: <strong>${item.precision}</strong>, Recall: <strong>${item.recall}</strong> sur ~${mat.test_samples} textes test).
            </p>
            <div class="cm-grid">
              <div></div><div class="cm-header">Prédit Positive</div><div class="cm-header">Prédit Negative</div>
              <div class="cm-header">Réel Positive</div>
              <div class="cm-cell cm-tp"><span class="cm-num">${mat.est_tp}</span><span class="cm-lbl">TP (${(mat.tp_rate * 100).toFixed(2)}%)</span></div>
              <div class="cm-cell cm-fn"><span class="cm-num">${mat.est_fn}</span><span class="cm-lbl">FN (${(mat.fn_rate * 100).toFixed(2)}%)</span></div>
              <div class="cm-header">Réel Negative</div>
              <div class="cm-cell cm-fp"><span class="cm-num">${mat.est_fp}</span><span class="cm-lbl">FP (${(mat.fp_rate * 100).toFixed(2)}%)</span></div>
              <div class="cm-cell cm-tn"><span class="cm-num">${mat.est_tn}</span><span class="cm-lbl">TN (${(mat.tn_rate * 100).toFixed(2)}%)</span></div>
            </div>
          `;
        }

        const lb = state.perf.liveBatchResult;
        const cmHtml = lb
          ? `
            <div class="meta-strip" style="margin:0.75rem 0;">
              <span><strong>Accuracy live:</strong> ${lb.metrics.accuracy}%</span>
              <span><strong>Precision:</strong> ${lb.metrics.precision}</span>
              <span><strong>Recall:</strong> ${lb.metrics.recall}</span>
              <span><strong>F1:</strong> ${lb.metrics.f1}</span>
              <span><strong>Moteur:</strong> ${escapeHtml(lb.model_version)}</span>
            </div>
            <div class="cm-grid">
              <div></div><div class="cm-header">Prédit Positive</div><div class="cm-header">Prédit Negative</div>
              <div class="cm-header">Réel Positive</div>
              <div class="cm-cell cm-tp"><span class="cm-num">${lb.confusion_matrix.tp}</span><span class="cm-lbl">Vrais Positifs</span></div>
              <div class="cm-cell cm-fn"><span class="cm-num">${lb.confusion_matrix.fn}</span><span class="cm-lbl">Faux Négatifs</span></div>
              <div class="cm-header">Réel Negative</div>
              <div class="cm-cell cm-fp"><span class="cm-num">${lb.confusion_matrix.fp}</span><span class="cm-lbl">Faux Positifs</span></div>
              <div class="cm-cell cm-tn"><span class="cm-num">${lb.confusion_matrix.tn}</span><span class="cm-lbl">Vrais Négatifs</span></div>
            </div>
          `
          : `<p class="muted" style="margin-top:0.5rem;">Cliquez sur « Exécuter matrice de confusion live » pour évaluer en temps réel le modèle actif sur les exemples étiquetés.</p>`;

        return `
          <div style="display:flex;gap:0.75rem;flex-wrap:wrap;align-items:center;margin-bottom:0.75rem;">
            <select id="cmLiveDom" class="input-select">
              ${m.domains
                .map((d) => `<option value="${d}" ${state.perf.cmDomain === d ? "selected" : ""}>${d}</option>`)
                .join("")}
            </select>
            <select id="cmLiveReg" class="input-select">
              <option value="separate" ${state.perf.cmRegime === "separate" ? "selected" : ""}>Séparé</option>
              <option value="concat_80k" ${state.perf.cmRegime === "concat_80k" ? "selected" : ""}>80k Concaténé</option>
            </select>
            <button class="btn-primary" id="runLiveBatchCmBtn">⚡ Exécuter matrice de confusion live</button>
          </div>
          ${cmHtml}
        `;
      };

      const v2Sep = m.v2_results.filter((r) => r.variant === "v2_tfidf" && r.regime === "separate");
      const v2Concat = m.v2_results.filter((r) => r.variant === "v2_tfidf" && r.regime === "concat_80k");

      el.innerHTML = `
        <div class="card" style="margin-bottom:1.25rem;">
          <div class="card-header">
            <h2 class="card-title">Métriques d'évaluation officielles (CSV réels)</h2>
            <div class="tabs-bar">
              <button class="tab-btn ${state.perf.datasetFilter === "v2_tfidf" ? "active" : ""}" data-ds="v2_tfidf">V2 + TF-IDF</button>
              <button class="tab-btn ${state.perf.datasetFilter === "v2_only" ? "active" : ""}" data-ds="v2_only">V2 Seul</button>
              <button class="tab-btn ${state.perf.datasetFilter === "v1" ? "active" : ""}" data-ds="v1">V1 (Precision/Recall/F1)</button>
              <select id="perfRegFilter" class="input-select" style="padding:0.32rem 0.65rem;">
                <option value="all" ${state.perf.regimeFilter === "all" ? "selected" : ""}>Tous régimes</option>
                <option value="separate" ${state.perf.regimeFilter === "separate" ? "selected" : ""}>Séparé</option>
                <option value="concat_80k" ${state.perf.regimeFilter === "concat_80k" ? "selected" : ""}>80k Concaténé</option>
              </select>
            </div>
          </div>
          <div class="table-wrap">${buildPerfTable()}</div>
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="card-header">
              <h2 class="card-title">Métriques d'équité V2 + TF-IDF par domaine</h2>
              <span class="pill-purple">Bal. Acc / F1-Macro / MCC / AUC</span>
            </div>
            <div class="chart-box-tall"><canvas id="chartPerfMulti"></canvas></div>
          </div>

          <div class="card">
            <div class="card-header">
              <h2 class="card-title">Matrice de confusion</h2>
              <div class="tabs-bar">
                <button class="tab-btn ${state.perf.cmTab === "v1_derived" ? "active" : ""}" data-cmtab="v1_derived">Test V1 (Exact)</button>
                <button class="tab-btn ${state.perf.cmTab === "live_batch" ? "active" : ""}" data-cmtab="live_batch">Évaluation Live</button>
              </div>
            </div>
            ${renderConfusionPanel()}
          </div>
        </div>

        <div class="card">
          <div class="card-header">
            <h2 class="card-title">Graphiques expérimentaux officiels du projet</h2>
            <span class="pill-cyan">Exportés depuis le notebook d'entraînement</span>
          </div>
          <div class="gallery-grid">
            ${(m.assets || [])
              .filter((a) => a.filename.startsWith("nt_") || a.filename.startsWith("paper_"))
              .map(
                (a) => `<div class="gallery-card">
                  <img src="${escapeHtml(a.url)}" alt="${escapeHtml(a.filename)}" loading="lazy" />
                  <div class="gallery-caption">${escapeHtml(a.filename)}</div>
                </div>`
              )
              .join("")}
          </div>
        </div>
      `;

      Charts.renderMultiMetricsBar("chartPerfMulti", v2Sep, v2Concat);

      document.querySelectorAll("[data-ds]").forEach((b) =>
        b.addEventListener("click", () => {
          state.perf.datasetFilter = b.dataset.ds;
          renderPerformance();
        })
      );
      document.getElementById("perfRegFilter").addEventListener("change", (e) => {
        state.perf.regimeFilter = e.target.value;
        renderPerformance();
      });
      document.querySelectorAll("[data-cmtab]").forEach((b) =>
        b.addEventListener("click", () => {
          state.perf.cmTab = b.dataset.cmtab;
          renderPerformance();
        })
      );
      document.getElementById("cmDomSel")?.addEventListener("change", (e) => {
        state.perf.cmDomain = e.target.value;
        renderPerformance();
      });
      document.getElementById("cmRegSel")?.addEventListener("change", (e) => {
        state.perf.cmRegime = e.target.value;
        renderPerformance();
      });
      document.getElementById("cmLiveDom")?.addEventListener("change", (e) => {
        state.perf.cmDomain = e.target.value;
      });
      document.getElementById("cmLiveReg")?.addEventListener("change", (e) => {
        state.perf.cmRegime = e.target.value;
      });
      document.getElementById("runLiveBatchCmBtn")?.addEventListener("click", async () => {
        const dom = state.perf.cmDomain;
        const reg = state.perf.cmRegime;
        const exList = (state.examples[dom] || []).filter((x) => x.expected === "Positive" || x.expected === "Negative");
        const extraNeg = {
          AIRLINE: "Delayed again for 4 hours, worst airline service.",
          GOP: "Terrible debate performance, zero substance.",
          IMDB: "Boring, awful script and terrible acting throughout.",
          TECH_ENTITY: "Crashes nonstop, buggy update and awful performance.",
        };
        const items = [
          ...exList.map((x) => ({ text: x.text, true_label: x.expected === "Positive" ? 1 : 0 })),
          { text: extraNeg[dom] || "Very bad experience.", true_label: 0 },
        ];
        try {
          state.perf.liveBatchResult = await Api.evaluateBatch({
            domain: dom,
            regime: reg,
            version: state.settings.defaultVersion,
            items,
          });
          renderPerformance();
        } catch (err) {
          showToast(err.message, true);
        }
      });
    } catch (err) {
      el.innerHTML = errorBox(err.message);
    }
  }

  // ==================== PAGE 5: HISTORY ====================
  async function renderHistory() {
    const el = document.getElementById("page-history");
    el.innerHTML = loadingBox("Chargement de l'historique des analyses...");
    try {
      const f = state.historyFilters;
      const data = await Api.getHistory(f);
      state.history = data.items || [];
      document.getElementById("historyCountBadge").textContent = String(data.count || 0);

      const rowsHtml = state.history.length
        ? state.history
            .map(
              (item) => `
          <tr>
            <td class="text-clip" title="${escapeHtml(item.text)}">${escapeHtml(item.text)}</td>
            <td><span class="pill-cyan">${escapeHtml(item.domain)}</span></td>
            <td>${escapeHtml(item.regime_label)}</td>
            <td>${sentimentBadge(item.sentiment)}</td>
            <td class="mono">${Number(item.confidence).toFixed(2)}%</td>
            <td class="muted">${new Date(item.timestamp).toLocaleString("fr-FR")}</td>
            <td>
              <button class="btn-danger-sm" data-del-id="${escapeHtml(item.id)}">Suppr.</button>
            </td>
          </tr>`
            )
            .join("")
        : `<tr><td colspan="7">${emptyBox(
            "Historique vide ou aucun résultat pour ce filtre",
            "Analysez des exemples dans Sentiment Analyzer pour alimenter l'historique."
          )}</td></tr>`;

      el.innerHTML = `
        <div class="card">
          <div class="card-header">
            <h2 class="card-title">Historique des prédictions (${data.count})</h2>
            <div style="display:flex;gap:0.55rem;flex-wrap:wrap;">
              <button class="btn-secondary-sm" id="histExportCsv">↓ Exporter CSV</button>
              <button class="btn-danger-sm" id="histClearBtn">Tout effacer</button>
            </div>
          </div>

          <div class="form-grid" style="grid-template-columns:2fr 1fr 1fr 1fr;">
            <input type="text" id="histSearch" class="input-text" placeholder="Rechercher dans les textes..." value="${escapeHtml(
              f.q
            )}" />
            <select id="histDom" class="input-select">
              <option value="ALL">Tous domaines</option>
              ${["AIRLINE", "GOP", "IMDB", "TECH_ENTITY"]
                .map((d) => `<option value="${d}" ${f.domain === d ? "selected" : ""}>${d}</option>`)
                .join("")}
            </select>
            <select id="histSent" class="input-select">
              <option value="all">Tous sentiments</option>
              <option value="Positive" ${f.sentiment === "Positive" ? "selected" : ""}>Positive</option>
              <option value="Negative" ${f.sentiment === "Negative" ? "selected" : ""}>Negative</option>
              <option value="Neutral" ${f.sentiment === "Neutral" ? "selected" : ""}>Neutral</option>
            </select>
            <select id="histReg" class="input-select">
              <option value="all">Tous régimes</option>
              <option value="separate" ${f.regime === "separate" ? "selected" : ""}>Séparé</option>
              <option value="concat_80k" ${f.regime === "concat_80k" ? "selected" : ""}>80k Concaténé</option>
            </select>
          </div>

          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Texte analysé</th><th>Domaine</th><th>Régime</th><th>Sentiment</th><th>Confiance</th><th>Horodatage</th><th>Action</th>
                </tr>
              </thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        </div>
      `;

      document.getElementById("histSearch").addEventListener("change", (e) => {
        state.historyFilters.q = e.target.value;
        renderHistory();
      });
      document.getElementById("histDom").addEventListener("change", (e) => {
        state.historyFilters.domain = e.target.value;
        renderHistory();
      });
      document.getElementById("histSent").addEventListener("change", (e) => {
        state.historyFilters.sentiment = e.target.value;
        renderHistory();
      });
      document.getElementById("histReg").addEventListener("change", (e) => {
        state.historyFilters.regime = e.target.value;
        renderHistory();
      });

      document.querySelectorAll("[data-del-id]").forEach((b) =>
        b.addEventListener("click", async () => {
          await Api.deleteHistoryItem(b.dataset.delId);
          renderHistory();
        })
      );

      document.getElementById("histClearBtn").addEventListener("click", async () => {
        await Api.clearHistory();
        showToast("Historique effacé.");
        renderHistory();
      });

      document.getElementById("histExportCsv").addEventListener("click", () => {
        if (!state.history.length) return showToast("Aucune donnée à exporter.", true);
        const header = "id,timestamp,domain,regime,sentiment,confidence,text\n";
        const body = state.history
          .map(
            (r) =>
              `"${r.id}","${r.timestamp}","${r.domain}","${r.regime}","${r.sentiment}",${r.confidence},"${String(
                r.text
              ).replace(/"/g, '""')}"`
          )
          .join("\n");
        const blob = new Blob([header + body], { type: "text/csv;charset=utf-8;" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "colstm_history.csv";
        a.click();
      });
    } catch (err) {
      el.innerHTML = errorBox(err.message);
    }
  }

  // ==================== SETTINGS & BOOTSTRAP ====================
  function bindGlobalEvents() {
    document.querySelectorAll(".nav-item").forEach((btn) =>
      btn.addEventListener("click", () => navigate(btn.dataset.page))
    );
    document.querySelectorAll("[data-goto]").forEach((btn) =>
      btn.addEventListener("click", () => navigate(btn.dataset.goto))
    );
    document.getElementById("openSidebarBtn").addEventListener("click", () =>
      document.getElementById("sidebar").classList.add("open")
    );
    document.getElementById("closeSidebarBtn").addEventListener("click", () =>
      document.getElementById("sidebar").classList.remove("open")
    );

    const modal = document.getElementById("settingsModal");
    const marginSlider = document.getElementById("settingMargin");
    const marginVal = document.getElementById("settingMarginVal");
    marginSlider.addEventListener("input", () => {
      marginVal.textContent = `±${marginSlider.value}%`;
    });

    document.getElementById("openSettingsBtn").addEventListener("click", () => {
      document.getElementById("settingTheme").value = state.settings.theme;
      document.getElementById("settingVersion").value = state.settings.defaultVersion;
      marginSlider.value = state.settings.neutralMargin;
      marginVal.textContent = `±${state.settings.neutralMargin}%`;
      modal.classList.remove("hidden");
    });

    document.getElementById("closeSettingsBtn").addEventListener("click", () => modal.classList.add("hidden"));
    document.getElementById("saveSettingsBtn").addEventListener("click", () => {
      state.settings.theme = document.getElementById("settingTheme").value;
      state.settings.defaultVersion = document.getElementById("settingVersion").value;
      state.settings.neutralMargin = Number(marginSlider.value);
      state.analyzer.version = state.settings.defaultVersion;
      localStorage.setItem("colstm_theme", state.settings.theme);
      localStorage.setItem("colstm_version", state.settings.defaultVersion);
      localStorage.setItem("colstm_margin", String(state.settings.neutralMargin));
      applyTheme(state.settings.theme);
      modal.classList.add("hidden");
      showToast("Paramètres enregistrés.");
      if (state.currentPage === "analyzer") renderAnalyzer();
    });

    document.getElementById("sidebarReloadBtn").addEventListener("click", async () => {
      try {
        const res = await Api.reloadModels();
        updateSidebarAndTopbar({ ...state.status, inventory: res.inventory });
        showToast("Modèles rescannés depuis le disque.");
      } catch (err) {
        showToast(err.message, true);
      }
    });
  }

  async function init() {
    applyTheme(state.settings.theme);
    bindGlobalEvents();
    try {
      const [statusData, examplesData] = await Promise.all([Api.getStatus(), Api.getExamples()]);
      updateSidebarAndTopbar(statusData);
      state.examples = examplesData.examples || {};
      await navigate("dashboard");
    } catch (err) {
      document.getElementById("page-dashboard").innerHTML = errorBox(
        `Impossible de contacter le backend FastAPI : ${err.message}`
      );
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();

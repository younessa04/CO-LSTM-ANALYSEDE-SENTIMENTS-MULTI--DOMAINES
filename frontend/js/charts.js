/** Chart.js v4 dark-theme builders for CO-LSTM Neural Intelligence. */
const Charts = (() => {
  const instances = {};

  function destroy(id) {
    if (instances[id]) {
      instances[id].destroy();
      delete instances[id];
    }
  }

  const BASE_SCALES = {
    x: {
      ticks: { color: "#94A3B8", font: { size: 11 } },
      grid: { color: "rgba(148, 163, 184, 0.08)" },
    },
    y: {
      ticks: { color: "#94A3B8", font: { size: 11 } },
      grid: { color: "rgba(148, 163, 184, 0.10)" },
    },
  };

  function renderSentimentDoughnut(canvasId, dist) {
    destroy(canvasId);
    const canvas = document.getElementById(canvasId);
    if (!canvas || typeof Chart === "undefined") return;

    const pos = dist.Positive || 0;
    const neg = dist.Negative || 0;
    const neu = dist.Neutral || 0;
    const total = pos + neg + neu;

    const data = total > 0 ? [pos, neg, neu] : [1, 0, 0];
    const labels =
      total > 0
        ? ["Positive", "Negative", "Neutral (zone τ)"]
        : ["Aucune analyse enregistrée"];
    const colors = total > 0 ? ["#22C55E", "#F43F5E", "#F59E0B"] : ["#334155"];

    instances[canvasId] = new Chart(canvas, {
      type: "doughnut",
      data: {
        labels,
        datasets: [
          {
            data,
            backgroundColor: colors,
            borderColor: "#151D32",
            borderWidth: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "66%",
        plugins: {
          legend: {
            position: "bottom",
            labels: { color: "#F8FAFC", padding: 14, usePointStyle: true },
          },
          tooltip: {
            callbacks: {
              label: (ctx) =>
                total > 0 ? `${ctx.label}: ${ctx.raw} (${((ctx.raw / total) * 100).toFixed(1)}%)` : "Lancez une analyse dans Sentiment Analyzer",
            },
          },
        },
      },
    });
  }

  function renderDomainComparisonBar(canvasId, comparisonRows) {
    destroy(canvasId);
    const canvas = document.getElementById(canvasId);
    if (!canvas || typeof Chart === "undefined" || !comparisonRows?.length) return;

    const labels = comparisonRows.map((r) => r.domain);
    instances[canvasId] = new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Article (Réf.)",
            data: comparisonRows.map((r) => r.article_ref),
            backgroundColor: "rgba(148, 163, 184, 0.55)",
            borderRadius: 5,
          },
          {
            label: "Original Séparé",
            data: comparisonRows.map((r) => r.original_separate),
            backgroundColor: "rgba(245, 158, 11, 0.72)",
            borderRadius: 5,
          },
          {
            label: "V1 Séparé",
            data: comparisonRows.map((r) => r.v1_separate),
            backgroundColor: "rgba(34, 211, 238, 0.75)",
            borderRadius: 5,
          },
          {
            label: "V2+TF-IDF 80k",
            data: comparisonRows.map((r) => r.v2_tfidf_concat),
            backgroundColor: "rgba(139, 92, 246, 0.85)",
            borderRadius: 5,
          },
          {
            label: "V2+TF-IDF Séparé",
            data: comparisonRows.map((r) => r.v2_tfidf_separate),
            backgroundColor: "rgba(34, 197, 94, 0.88)",
            borderRadius: 5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          ...BASE_SCALES,
          y: { ...BASE_SCALES.y, min: 70, max: 100, title: { display: true, text: "Accuracy (%)", color: "#94A3B8" } },
        },
        plugins: {
          legend: { position: "bottom", labels: { color: "#F8FAFC", usePointStyle: true, padding: 12 } },
        },
      },
    });
  }

  function renderMultiDomainLiveBar(canvasId, results) {
    destroy(canvasId);
    const canvas = document.getElementById(canvasId);
    if (!canvas || typeof Chart === "undefined" || !results?.length) return;

    instances[canvasId] = new Chart(canvas, {
      type: "bar",
      data: {
        labels: results.map((r) => r.domain),
        datasets: [
          {
            label: "Probabilité Positive (%)",
            data: results.map((r) => r.probabilities.positive),
            backgroundColor: "rgba(34, 197, 94, 0.82)",
            borderRadius: 6,
          },
          {
            label: "Probabilité Negative (%)",
            data: results.map((r) => r.probabilities.negative),
            backgroundColor: "rgba(244, 63, 94, 0.80)",
            borderRadius: 6,
          },
          {
            label: "Seuil calibré τ (%)",
            data: results.map((r) => Number((r.threshold * 100).toFixed(2))),
            type: "line",
            borderColor: "#22D3EE",
            backgroundColor: "#22D3EE",
            borderWidth: 2,
            tension: 0.25,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          ...BASE_SCALES,
          y: { ...BASE_SCALES.y, min: 0, max: 100 },
        },
        plugins: {
          legend: { position: "bottom", labels: { color: "#F8FAFC", usePointStyle: true } },
        },
      },
    });
  }

  function renderMultiMetricsBar(canvasId, v2SepRows, v2ConcatRows) {
    destroy(canvasId);
    const canvas = document.getElementById(canvasId);
    if (!canvas || typeof Chart === "undefined" || !v2SepRows?.length) return;

    instances[canvasId] = new Chart(canvas, {
      type: "bar",
      data: {
        labels: v2SepRows.map((r) => r.domain),
        datasets: [
          {
            label: "Bal. Acc Séparé",
            data: v2SepRows.map((r) => r.balanced_accuracy / 100),
            backgroundColor: "rgba(34, 211, 238, 0.82)",
            borderRadius: 5,
          },
          {
            label: "F1-Macro Séparé",
            data: v2SepRows.map((r) => r.f1_macro),
            backgroundColor: "rgba(139, 92, 246, 0.85)",
            borderRadius: 5,
          },
          {
            label: "MCC Séparé",
            data: v2SepRows.map((r) => r.mcc),
            backgroundColor: "rgba(245, 158, 11, 0.82)",
            borderRadius: 5,
          },
          {
            label: "AUC-ROC Séparé",
            data: v2SepRows.map((r) => r.auc_roc),
            backgroundColor: "rgba(34, 197, 94, 0.85)",
            borderRadius: 5,
          },
          {
            label: "AUC-ROC 80k",
            data: v2ConcatRows.map((r) => r.auc_roc),
            backgroundColor: "rgba(148, 163, 184, 0.55)",
            borderRadius: 5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          ...BASE_SCALES,
          y: { ...BASE_SCALES.y, min: 0.45, max: 1.02 },
        },
        plugins: {
          legend: { position: "bottom", labels: { color: "#F8FAFC", usePointStyle: true } },
        },
      },
    });
  }

  return {
    renderSentimentDoughnut,
    renderDomainComparisonBar,
    renderMultiDomainLiveBar,
    renderMultiMetricsBar,
  };
})();

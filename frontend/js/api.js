/** Clean REST client separating frontend from FastAPI inference backend. */
const Api = (() => {
  async function request(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = data.detail || `Erreur HTTP ${res.status}`;
      throw new Error(msg);
    }
    return data;
  }

  return {
    getStatus: () => request("/api/status"),
    reloadModels: () => request("/api/models/reload", { method: "POST" }),
    getExamples: () => request("/api/examples"),
    getDashboard: () => request("/api/dashboard"),
    getMetrics: () => request("/api/metrics"),
    predict: (payload) =>
      request("/api/predict", { method: "POST", body: JSON.stringify(payload) }),
    compareRegimes: (payload) =>
      request("/api/compare-regimes", { method: "POST", body: JSON.stringify(payload) }),
    analyzeMultiDomain: (payload) =>
      request("/api/multi-domain", { method: "POST", body: JSON.stringify(payload) }),
    evaluateBatch: (payload) =>
      request("/api/evaluate-batch", { method: "POST", body: JSON.stringify(payload) }),
    getHistory: (params = {}) => {
      const qs = new URLSearchParams();
      Object.entries(params).forEach(([k, v]) => {
        if (v !== undefined && v !== null && v !== "") qs.append(k, v);
      });
      const suffix = qs.toString() ? `?${qs.toString()}` : "";
      return request(`/api/history${suffix}`);
    },
    deleteHistoryItem: (id) => request(`/api/history/${encodeURIComponent(id)}`, { method: "DELETE" }),
    clearHistory: () => request("/api/history", { method: "DELETE" }),
  };
})();

"""FastAPI Backend Server for CO-LSTM Neural Sentiment Intelligence Dashboard."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .inference import HistoryStore, ModelRegistry
from .metrics_loader import (
    ASSETS_DIR,
    CURATED_EXAMPLES,
    DOMAIN_META,
    SUPPORTED_DOMAINS,
    derive_v1_confusion_rates,
    load_comparison_table,
    load_v1_results,
    load_v2_results,
)

WEB_APP_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = WEB_APP_DIR / "frontend"

app = FastAPI(
    title="CO-LSTM Neural Sentiment Intelligence API",
    description="Backend d'inférence réel 100% Sans Transformer (V2 + TF-IDF & V1) — Séparé & 80k Concaténé.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

registry = ModelRegistry()
history_store = HistoryStore()


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)
    domain: str = Field(default="AIRLINE")
    regime: str = Field(default="separate", pattern="^(separate|concat_80k)$")
    version: str = Field(default="auto", pattern="^(auto|v2_tfidf|v2_only|v1)$")
    neutral_margin: float = Field(default=0.05, ge=0.0, le=0.15)
    save_history: bool = True


class CompareRegimesRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)
    domain: str = Field(default="AIRLINE")
    version: str = Field(default="auto", pattern="^(auto|v2_tfidf|v2_only|v1)$")
    neutral_margin: float = Field(default=0.05, ge=0.0, le=0.15)
    save_history: bool = True


class MultiDomainRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)
    domains: List[str] = Field(default_factory=lambda: list(SUPPORTED_DOMAINS))
    regime: str = Field(default="separate", pattern="^(separate|concat_80k)$")
    version: str = Field(default="auto", pattern="^(auto|v2_tfidf|v2_only|v1)$")
    neutral_margin: float = Field(default=0.05, ge=0.0, le=0.15)


class BatchItem(BaseModel):
    text: str
    true_label: int = Field(..., ge=0, le=1)


class EvaluateBatchRequest(BaseModel):
    domain: str = Field(default="AIRLINE")
    regime: str = Field(default="separate", pattern="^(separate|concat_80k)$")
    version: str = Field(default="auto", pattern="^(auto|v2_tfidf|v2_only|v1)$")
    items: List[BatchItem] = Field(..., min_length=1, max_length=200)


@app.get("/api/status")
def api_status() -> Dict[str, Any]:
    inv = registry.inventory
    return {
        "model_name": "CO-LSTM (100% Sans Transformer)",
        "domains": SUPPORTED_DOMAINS,
        "domain_meta": DOMAIN_META,
        "regimes": [
            {"id": "separate", "label": "Modèle Séparé (Spécialisé par domaine)"},
            {"id": "concat_80k", "label": "Modèle Concaténé (80k Multi-domaines)"},
        ],
        "sentiment_classes": {
            "trained_binary": ["Positive", "Negative"],
            "ui_states": ["Positive", "Negative", "Neutral (zone d'incertitude autour du seuil τ)"],
            "count_trained": 2,
        },
        "inventory": inv,
    }


@app.post("/api/models/reload")
def api_reload_models() -> Dict[str, Any]:
    inv = registry.scan_artifacts()
    return {"status": "reloaded", "inventory": inv}


@app.get("/api/examples")
def api_examples() -> Dict[str, Any]:
    return {"domains": SUPPORTED_DOMAINS, "examples": CURATED_EXAMPLES}


@app.get("/api/dashboard")
def api_dashboard() -> Dict[str, Any]:
    v2_rows = load_v2_results()
    v1_rows = load_v1_results()
    comp_rows = load_comparison_table()
    recent = history_store.list(limit=8)
    all_hist = history_store.list(limit=500)

    v2_sep = [r for r in v2_rows if r["variant"] == "v2_tfidf" and r["regime"] == "separate"]
    v2_80k = [r for r in v2_rows if r["variant"] == "v2_tfidf" and r["regime"] == "concat_80k"]
    v1_sep = [r for r in v1_rows if r["regime"] == "separate"]

    avg_v2_sep = round(sum(r["accuracy"] for r in v2_sep) / len(v2_sep), 2) if v2_sep else None
    avg_v2_80k = round(sum(r["accuracy"] for r in v2_80k) / len(v2_80k), 2) if v2_80k else None
    avg_v1_sep = round(sum(r["accuracy"] for r in v1_sep) / len(v1_sep), 2) if v1_sep else None
    avg_article = round(sum(r["article_ref"] for r in comp_rows) / len(comp_rows), 2) if comp_rows else None
    avg_orig_80k = round(sum(r["original_concat"] for r in comp_rows) / len(comp_rows), 2) if comp_rows else None

    dist = {"Positive": 0, "Negative": 0, "Neutral": 0}
    for h in all_hist:
        s = h.get("sentiment")
        if s in dist:
            dist[s] += 1

    return {
        "kpis": {
            "model_name": "CO-LSTM V2 + TF-IDF",
            "supported_domains": len(SUPPORTED_DOMAINS),
            "sentiment_classes": 2,
            "sentiment_classes_label": "2 entraînées (+ zone Neutre)",
            "v2_tfidf_separate_avg_accuracy": avg_v2_sep,
            "v2_tfidf_concat_avg_accuracy": avg_v2_80k,
            "v1_separate_avg_accuracy": avg_v1_sep,
            "article_ref_avg_accuracy": avg_article,
            "gain_vs_original_80k": round(avg_v2_80k - avg_orig_80k, 2) if (avg_v2_80k and avg_orig_80k) else None,
            "total_dataset_samples": sum(d["total_samples"] for d in DOMAIN_META.values()),
            "total_predictions_logged": len(all_hist),
        },
        "sentiment_distribution_history": dist,
        "v2_tfidf_separate": v2_sep,
        "v2_tfidf_concat_80k": v2_80k,
        "comparison": comp_rows,
        "recent_predictions": recent,
        "inventory": registry.inventory,
    }


@app.get("/api/metrics")
def api_metrics() -> Dict[str, Any]:
    v2_rows = load_v2_results()
    v1_rows = load_v1_results()
    comp_rows = load_comparison_table()

    v1_confusion = [
        {
            "domain": r["domain"],
            "regime": r["regime"],
            "accuracy": r["accuracy"],
            "precision": r["precision"],
            "recall": r["recall"],
            "f1_positive": r["f1_positive"],
            "auc_roc": r["auc_roc"],
            "threshold": r["threshold"],
            "matrix": derive_v1_confusion_rates(r),
        }
        for r in v1_rows
    ]

    assets = [
        {
            "id": p.stem,
            "filename": p.name,
            "url": f"/assets/{p.name}",
        }
        for p in sorted(ASSETS_DIR.glob("*.png"))
        if p.name.startswith(("nt_", "paper_", "diag_"))
    ]

    return {
        "domains": SUPPORTED_DOMAINS,
        "domain_meta": DOMAIN_META,
        "v2_results": v2_rows,
        "v1_results": v1_rows,
        "v1_confusion_derived": v1_confusion,
        "comparison": comp_rows,
        "assets": assets,
    }


@app.post("/api/predict")
def api_predict(req: PredictRequest) -> Dict[str, Any]:
    try:
        res = registry.predict(
            text=req.text,
            domain=req.domain,
            regime=req.regime,
            version=req.version,
            neutral_margin=req.neutral_margin,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if req.save_history:
        history_store.add(res)
    return res


@app.post("/api/compare-regimes")
def api_compare_regimes(req: CompareRegimesRequest) -> Dict[str, Any]:
    """Run BOTH Separate (domain-specialized) and Concatenated (80k) models on the same text."""
    try:
        sep_res = registry.predict(
            text=req.text,
            domain=req.domain,
            regime="separate",
            version=req.version,
            neutral_margin=req.neutral_margin,
        )
        concat_res = registry.predict(
            text=req.text,
            domain=req.domain,
            regime="concat_80k",
            version=req.version,
            neutral_margin=req.neutral_margin,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if req.save_history:
        history_store.add(sep_res)
        history_store.add(concat_res)

    return {
        "text": req.text.strip(),
        "domain": req.domain.upper(),
        "agreement": sep_res["sentiment"] == concat_res["sentiment"],
        "binary_agreement": sep_res["binary_decision"] == concat_res["binary_decision"],
        "prob_delta_points": round(
            sep_res["probabilities"]["positive"] - concat_res["probabilities"]["positive"], 2
        ),
        "separate": sep_res,
        "concat_80k": concat_res,
    }


@app.post("/api/multi-domain")
def api_multi_domain(req: MultiDomainRequest) -> Dict[str, Any]:
    domains = [d.upper() for d in req.domains if d.upper() in SUPPORTED_DOMAINS]
    if not domains:
        raise HTTPException(status_code=400, detail="Sélectionnez au moins un domaine valide.")

    results: List[Dict[str, Any]] = []
    for dom in domains:
        try:
            r = registry.predict(
                text=req.text,
                domain=dom,
                regime=req.regime,
                version=req.version,
                neutral_margin=req.neutral_margin,
            )
            results.append(r)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
    return {"text": req.text.strip(), "regime": req.regime, "results": results}


@app.post("/api/evaluate-batch")
def api_evaluate_batch(req: EvaluateBatchRequest) -> Dict[str, Any]:
    """Compute a 100% live real confusion matrix on user-supplied labeled examples."""
    tp = fp = fn = tn = 0
    details = []
    used_version = registry.inventory["active_default"]
    for item in req.items:
        try:
            pred = registry.predict(
                text=item.text,
                domain=req.domain,
                regime=req.regime,
                version=req.version,
                neutral_margin=0.0,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

        used_version = pred["model_version"]
        y_pred = 1 if pred["binary_decision"] == "Positive" else 0
        y_true = int(item.true_label)
        if y_true == 1 and y_pred == 1:
            tp += 1
        elif y_true == 0 and y_pred == 1:
            fp += 1
        elif y_true == 1 and y_pred == 0:
            fn += 1
        else:
            tn += 1

        details.append({
            "text": item.text,
            "true_label": "Positive" if y_true == 1 else "Negative",
            "predicted": pred["binary_decision"],
            "prob_positive": pred["probabilities"]["positive"],
            "correct": y_true == y_pred,
        })

    total = len(req.items)
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) else 0.0

    return {
        "domain": req.domain.upper(),
        "regime": req.regime,
        "model_version": used_version,
        "total": total,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "metrics": {
            "accuracy": round(acc * 100.0, 2),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        },
        "details": details,
    }


@app.get("/api/history")
def api_history(
    domain: Optional[str] = Query(default=None),
    sentiment: Optional[str] = Query(default=None),
    regime: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=500),
) -> Dict[str, Any]:
    items = history_store.list(domain=domain, sentiment=sentiment, regime=regime, query=q, limit=limit)
    return {"count": len(items), "items": items}


@app.delete("/api/history")
def api_clear_history() -> Dict[str, Any]:
    history_store.clear()
    return {"status": "cleared"}


@app.delete("/api/history/{item_id}")
def api_delete_history_item(item_id: str) -> Dict[str, Any]:
    ok = history_store.delete(item_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Entrée introuvable.")
    return {"status": "deleted", "id": item_id}


if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")

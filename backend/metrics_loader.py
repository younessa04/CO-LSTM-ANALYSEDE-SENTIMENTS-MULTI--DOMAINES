"""Load real evaluation metrics from project CSV files (never fabricates metrics)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTRANS_DIR = PROJECT_ROOT / "resultas des modéles" / "notransformers"
ASSETS_DIR = PROJECT_ROOT / "rapport_assets"

SUPPORTED_DOMAINS = ["AIRLINE", "GOP", "IMDB", "TECH_ENTITY"]

DOMAIN_META: Dict[str, Dict[str, Any]] = {
    "AIRLINE": {
        "name": "AIRLINE",
        "title": "US Airline Tweets",
        "source": "Tweets.csv",
        "total_samples": 11541,
        "test_samples": 3463,
        "max_len_v2": 64,
        "class_balance": "~80% Négatif / ~20% Positif",
        "description": "Avis courts de passagers sur 6 compagnies aériennes américaines (fort déséquilibre et hashtags).",
    },
    "GOP": {
        "name": "GOP",
        "title": "First GOP Debate",
        "source": "Sentiment.csv",
        "total_samples": 10729,
        "test_samples": 3219,
        "max_len_v2": 64,
        "class_balance": "~80% Négatif / ~20% Positif",
        "description": "Tweets politiques sur le débat présidentiel US (ironie, noms propres, forte asymétrie).",
    },
    "IMDB": {
        "name": "IMDB",
        "title": "IMDb Movie Reviews",
        "source": "IMDB Dataset.csv",
        "total_samples": 50000,
        "test_samples": 15000,
        "max_len_v2": 160,
        "class_balance": "50% Négatif / 50% Positif",
        "description": "Critiques longues de cinéma (200+ mots, négations complexes et structures narratives).",
    },
    "TECH_ENTITY": {
        "name": "TECH_ENTITY",
        "title": "Twitter Tech & Gaming Entities",
        "source": "twitter_training.csv",
        "total_samples": 43013,
        "test_samples": 12904,
        "max_len_v2": 80,
        "class_balance": "Quasi équilibré",
        "description": "Tweets ciblant des marques et entités technologiques / gaming (vocabulaire spécialisé).",
    },
}

CURATED_EXAMPLES: Dict[str, List[Dict[str, str]]] = {
    "AIRLINE": [
        {
            "label": "Positif — Service & ponctualité",
            "expected": "Positive",
            "text": "@JetBlue Amazing crew and smooth boarding! #BestFlight ever, arrived 20 minutes early and the staff was super kind!",
        },
        {
            "label": "Négatif — Retard & hashtag CamelCase",
            "expected": "Negative",
            "text": "@United WORST experience ever! 5 hours delayed, lost my luggage and nobody helped at the gate. #WorstAirline #NeverAgain",
        },
        {
            "label": "Négation complexe",
            "expected": "Negative",
            "text": "@AmericanAir I would not recommend this flight to anyone. The seats were not comfortable and the cabin was barely clean.",
        },
        {
            "label": "Nuancé / Mitigé",
            "expected": "Mixed",
            "text": "@SouthwestAir Flight departed on time which was nice, but the boarding process was chaotic and Wi-Fi didn't work.",
        },
    ],
    "GOP": [
        {
            "label": "Positif — Soutien débat",
            "expected": "Positive",
            "text": "Strong, clear and inspiring answer on economic growth tonight! Best performance on the #GOPDebate stage by far.",
        },
        {
            "label": "Négatif — Critique directe",
            "expected": "Negative",
            "text": "Complete disaster at the #GOPDebate. Total waste of time, zero real policy answers and endless shouting.",
        },
        {
            "label": "Négation & contraste politique",
            "expected": "Negative",
            "text": "He sounded confident at first, but he never actually answered the healthcare question and refused to clarify his plan.",
        },
        {
            "label": "Nuancé / Ambigu",
            "expected": "Mixed",
            "text": "Interesting point on tax reform during the #GOPDebate, though the foreign policy section felt weak and rushed.",
        },
    ],
    "IMDB": [
        {
            "label": "Positif — Critique longue enthousiaste",
            "expected": "Positive",
            "text": "An absolute masterpiece of modern cinema. The cinematography is breathtaking, the performances feel deeply authentic, and the screenplay keeps you invested until the final scene. Easily one of the finest films I have watched in years.",
        },
        {
            "label": "Négatif — Critique longue déçue",
            "expected": "Negative",
            "text": "I really wanted to like this movie because of the talented cast, but the script is painfully predictable and dull. The pacing drags endlessly, the dialogue feels forced, and the ending makes no sense at all. A complete waste of two hours.",
        },
        {
            "label": "Négation piégeuse (Positif)",
            "expected": "Positive",
            "text": "Do not listen to the harsh reviews: this film is not boring at all. Despite a slow opening, it never loses its emotional core and delivers a brilliant finale.",
        },
        {
            "label": "Nuancé / Mitigé",
            "expected": "Mixed",
            "text": "The visual effects and soundtrack are impressive, yet the story feels somewhat generic and the main characters lack depth.",
        },
    ],
    "TECH_ENTITY": [
        {
            "label": "Positif — Produit & mise à jour",
            "expected": "Positive",
            "text": "Loving the new @NVIDIA driver update! Frame rates jumped massively in Cyberpunk and temperatures stay super cool. Great engineering!",
        },
        {
            "label": "Négatif — Bug & crash",
            "expected": "Negative",
            "text": "This latest @Microsoft Windows update completely broke my audio and keeps crashing every 10 minutes. Absolutely unacceptable!",
        },
        {
            "label": "Négation & allcaps",
            "expected": "Negative",
            "text": "The new @PlayStation patch did NOT fix the matchmaking lag. Servers are still terrible and the game is barely playable.",
        },
        {
            "label": "Nuancé / Mitigé",
            "expected": "Mixed",
            "text": "The new @Apple MacBook battery life is fantastic, however the base storage is still too small for the asking price.",
        },
    ],
}


def _parse_w_from_model_name(name: str) -> Optional[float]:
    m = re.search(r"w\s*=\s*([0-9]*\.?[0-9]+)", str(name))
    return float(m.group(1)) if m else None


def load_v2_results() -> List[Dict[str, Any]]:
    path = NOTRANS_DIR / "results_v2_notransformer.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    rows: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        model_name = str(r["Modèle"])
        is_tfidf = "TFIDF" in model_name.upper()
        is_80k = "(80k" in model_name.lower()
        rows.append({
            "model": model_name,
            "domain": str(r["Domaine"]).upper(),
            "regime": "concat_80k" if is_80k else "separate",
            "variant": "v2_tfidf" if is_tfidf else "v2_only",
            "accuracy": float(r["Accuracy (%)"]),
            "balanced_accuracy": float(r["Balanced Acc (%)"]),
            "f1_macro": float(r["F1-Macro"]),
            "f1_weighted": float(r["F1-Pondéré"]),
            "mcc": float(r["MCC"]),
            "auc_roc": float(r["AUC-ROC"]),
            "pr_auc": float(r["PR-AUC"]),
            "threshold": float(r["Seuil"]),
            "ensemble_w": _parse_w_from_model_name(model_name),
        })
    return rows


def load_v1_results() -> List[Dict[str, Any]]:
    path = NOTRANS_DIR / "results_notransformer.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    rows: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        reg = str(r["Régime"]).lower()
        rows.append({
            "regime": "concat_80k" if reg == "80k" else "separate",
            "regime_tag": reg,
            "domain": str(r["Domaine"]).upper(),
            "accuracy": float(r["Accuracy (%)"]),
            "precision": float(r["Precision"]),
            "recall": float(r["Recall"]),
            "f1_positive": float(r["F1 (Positif)"]),
            "f1_weighted": float(r["F1 (Pondéré)"]),
            "auc_roc": float(r["AUC"]),
            "threshold": float(r["Seuil"]),
        })
    return rows


def load_comparison_table() -> List[Dict[str, Any]]:
    path = ASSETS_DIR / "comparison_v2_all.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    rows: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        rows.append({
            "domain": str(r["Domaine"]).upper(),
            "article_ref": float(r["Article (Réf.)"]),
            "original_concat": float(r["Original Concaténé"]),
            "original_separate": float(r["Original Séparé"]),
            "v1_separate": float(r["Aug. V1 Séparé"]),
            "v2_separate": float(r["V2 Seul Séparé"]),
            "v2_tfidf_concat": float(r["V2+TFIDF Concat. (80k)"]),
            "v2_tfidf_separate": float(r["V2+TFIDF Séparé"]),
        })
    return rows


def derive_v1_confusion_rates(row: Dict[str, Any]) -> Dict[str, Any]:
    """Algebraically derive normalized confusion rates from exact V1 (Accuracy, Precision, Recall)."""
    acc = row["accuracy"] / 100.0
    prec = row["precision"]
    rec = row["recall"]
    denom = (1.0 / prec - 1.0) + (1.0 / rec - 1.0)
    if denom <= 1e-9:
        return {}
    tp_r = (1.0 - acc) / denom
    fp_r = tp_r * (1.0 / prec - 1.0)
    fn_r = tp_r * (1.0 / rec - 1.0)
    tn_r = max(0.0, acc - tp_r)
    n_test = DOMAIN_META.get(row["domain"], {}).get("test_samples", 1000)
    return {
        "tp_rate": round(tp_r, 4),
        "fp_rate": round(fp_r, 4),
        "fn_rate": round(fn_r, 4),
        "tn_rate": round(tn_r, 4),
        "est_tp": int(round(tp_r * n_test)),
        "est_fp": int(round(fp_r * n_test)),
        "est_fn": int(round(fn_r * n_test)),
        "est_tn": int(round(tn_r * n_test)),
        "test_samples": n_test,
        "source": "exact_algebraic_from_recorded_acc_prec_rec",
    }


def get_optimal_params_map() -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    """Return (v2_tfidf_params, v1_thresholds) keyed by 'separate:<DOMAIN>' or 'concat_80k:<DOMAIN>'."""
    v2_params: Dict[str, Dict[str, float]] = {}
    for row in load_v2_results():
        if row["variant"] == "v2_tfidf":
            key = f"{row['regime']}:{row['domain']}"
            v2_params[key] = {
                "w": row["ensemble_w"] if row["ensemble_w"] is not None else 0.6,
                "threshold": row["threshold"],
            }
    v1_thresholds: Dict[str, float] = {}
    for row in load_v1_results():
        key = f"{row['regime']}:{row['domain']}"
        v1_thresholds[key] = row["threshold"]
    return v2_params, v1_thresholds

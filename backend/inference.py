"""Real PyTorch & scikit-learn inference engine + persistent history (zero fake outputs)."""
from __future__ import annotations

import json
import threading
import time
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import scipy.sparse as sp
import torch

from .architectures import CoLSTMNoTransformerAug, CoLSTMNoTransformerV2
from .metrics_loader import (
    NOTRANS_DIR,
    PROJECT_ROOT,
    SUPPORTED_DOMAINS,
    get_optimal_params_map,
)
from .preprocessing import (
    DOMAIN_MAX_LEN,
    MAX_LEN_V1,
    encode_v1,
    encode_v2,
    preprocess_v1,
    preprocess_v2,
)

HISTORY_FILE = Path(__file__).resolve().parents[1] / "history.json"
REGIME_TAGS = {
    ("separate", "AIRLINE"): "airline",
    ("separate", "GOP"): "gop",
    ("separate", "IMDB"): "imdb",
    ("separate", "TECH_ENTITY"): "tech_entity",
    ("concat_80k", "AIRLINE"): "80k",
    ("concat_80k", "GOP"): "80k",
    ("concat_80k", "IMDB"): "80k",
    ("concat_80k", "TECH_ENTITY"): "80k",
}


def _load_compat_tfidf(path: str) -> Tuple[Any, Any]:
    """Load sklearn TF-IDF FeatureUnion + LogisticRegression across 1.6 -> 1.3 pickle layouts."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feats, clf = joblib.load(path)
    transformers = getattr(feats, "transformer_list", [])
    for _, vec in transformers:
        tf = getattr(vec, "_tfidf", None)
        if tf is not None and not hasattr(tf, "_idf_diag") and "idf_" in tf.__dict__:
            idf_vec = tf.__dict__["idf_"]
            n = len(idf_vec)
            tf._idf_diag = sp.diags(idf_vec, offsets=0, shape=(n, n), format="csr", dtype=np.float64)
    return feats, clf


def _find_artifact(search_dirs: List[Path], stems: List[str], exts: List[str]) -> Optional[Path]:
    for d in search_dirs:
        if not d.exists():
            continue
        for stem in stems:
            for ext in exts:
                candidate = d / f"{stem}{ext}"
                if candidate.exists():
                    return candidate
                for p in sorted(d.glob(f"{stem} (*){ext}")):
                    if p.is_file():
                        return p
    return None


class ModelRegistry:
    """Thread-safe model discovery, lazy loading, and real inference for V2+TF-IDF and V1."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._v2_cache: Dict[str, Tuple[CoLSTMNoTransformerV2, Dict[str, int], Optional[Tuple[Any, Any]]]] = {}
        self._v1_cache: Dict[str, Tuple[CoLSTMNoTransformerAug, Dict[str, int]]] = {}
        self._v2_params, self._v1_thresholds = get_optimal_params_map()
        self.inventory: Dict[str, Any] = {}
        self.scan_artifacts()

    def _search_dirs(self) -> List[Path]:
        return [
            NOTRANS_DIR,
            NOTRANS_DIR / "v2",
            PROJECT_ROOT / "resultas des modéles",
            PROJECT_ROOT,
        ]

    def scan_artifacts(self) -> Dict[str, Any]:
        with self._lock:
            self._v2_cache.clear()
            self._v1_cache.clear()
            self._v2_params, self._v1_thresholds = get_optimal_params_map()
            dirs = self._search_dirs()

            v2_inv: Dict[str, Dict[str, Any]] = {}
            v1_inv: Dict[str, Dict[str, Any]] = {}

            for tag in ["airline", "gop", "imdb", "tech_entity", "80k"]:
                m_v2 = _find_artifact(dirs, [f"colstm_v2_{tag}_best"], [".pt", ".zip", ".pth"])
                v_v2 = _find_artifact(dirs, [f"vocab_v2_{tag}"], [".pt", ".zip", ".pth"])
                t_v2 = _find_artifact(dirs, [f"tfidf_v2_{tag}"], [".joblib", ".pkl"])
                v2_inv[tag] = {
                    "model": str(m_v2) if m_v2 else None,
                    "vocab": str(v_v2) if v_v2 else None,
                    "tfidf": str(t_v2) if t_v2 else None,
                    "ready_neural": bool(m_v2 and v_v2),
                    "ready_tfidf": bool(t_v2),
                    "ready_full": bool(m_v2 and v_v2 and t_v2),
                }

                m_v1 = _find_artifact(dirs, [f"colstm_notransformer_{tag}_best"], [".pt", ".zip", ".pth"])
                v_v1 = _find_artifact(dirs, [f"vocab_notransformer_{tag}"], [".pt", ".zip", ".pth"])
                v1_inv[tag] = {
                    "model": str(m_v1) if m_v1 else None,
                    "vocab": str(v_v1) if v_v1 else None,
                    "ready": bool(m_v1 and v_v1),
                }

            v2_full_count = sum(1 for v in v2_inv.values() if v["ready_full"])
            v2_neural_count = sum(1 for v in v2_inv.values() if v["ready_neural"])
            v1_count = sum(1 for v in v1_inv.values() if v["ready"])

            if v2_full_count > 0 or v2_neural_count > 0:
                active_default = "v2_tfidf"
            elif v1_count > 0:
                active_default = "v1"
            else:
                active_default = "none"

            self.inventory = {
                "device": str(self.device),
                "search_dir": str(NOTRANS_DIR),
                "active_default": active_default,
                "v2_full_ready": v2_full_count,
                "v2_neural_ready": v2_neural_count,
                "v1_ready": v1_count,
                "v2": v2_inv,
                "v1": v1_inv,
            }
            return self.inventory

    def _load_v2(self, tag: str) -> Tuple[CoLSTMNoTransformerV2, Dict[str, int], Optional[Tuple[Any, Any]]]:
        with self._lock:
            if tag in self._v2_cache:
                return self._v2_cache[tag]
            info = self.inventory["v2"].get(tag)
            if not info or not info["ready_neural"]:
                raise FileNotFoundError(
                    f"Les poids CO-LSTM V2 pour '{tag}' (colstm_v2_{tag}_best.pt & vocab_v2_{tag}.pt) "
                    f"ne sont pas présents dans {NOTRANS_DIR}."
                )
            sd = torch.load(info["model"], map_location=self.device, weights_only=False)
            vocab = torch.load(info["vocab"], map_location="cpu", weights_only=False)
            vocab_size, static_dim = sd["emb_static.weight"].shape
            _, dynamic_dim = sd["emb_dynamic.weight"].shape
            char_vocab_size = sd["char_emb.weight"].shape[0]
            model = CoLSTMNoTransformerV2(
                vocab_size=vocab_size,
                static_dim=static_dim,
                dynamic_dim=dynamic_dim,
                char_vocab_size=char_vocab_size,
            ).to(self.device)
            model.load_state_dict(sd)
            model.eval()

            tfidf_bundle = _load_compat_tfidf(info["tfidf"]) if info["tfidf"] else None
            self._v2_cache[tag] = (model, vocab, tfidf_bundle)
            return self._v2_cache[tag]

    def _load_v1(self, tag: str) -> Tuple[CoLSTMNoTransformerAug, Dict[str, int]]:
        with self._lock:
            if tag in self._v1_cache:
                return self._v1_cache[tag]
            info = self.inventory["v1"].get(tag)
            if not info or not info["ready"]:
                raise FileNotFoundError(
                    f"Les poids CO-LSTM V1 pour '{tag}' ne sont pas présents dans {NOTRANS_DIR}."
                )
            sd = torch.load(info["model"], map_location=self.device, weights_only=False)
            vocab = torch.load(info["vocab"], map_location="cpu", weights_only=False)
            vocab_size, static_dim = sd["emb_static.weight"].shape
            _, dynamic_dim = sd["emb_dynamic.weight"].shape
            model = CoLSTMNoTransformerAug(
                vocab_size=vocab_size,
                static_dim=static_dim,
                dynamic_dim=dynamic_dim,
            ).to(self.device)
            model.load_state_dict(sd)
            model.eval()
            self._v1_cache[tag] = (model, vocab)
            return self._v1_cache[tag]

    def _resolve_version(self, tag: str, requested_version: str) -> str:
        v2_info = self.inventory["v2"].get(tag, {})
        v1_info = self.inventory["v1"].get(tag, {})

        if requested_version == "auto":
            if v2_info.get("ready_full"):
                return "v2_tfidf"
            if v2_info.get("ready_neural"):
                return "v2_only"
            if v1_info.get("ready"):
                return "v1"
            raise FileNotFoundError(f"Aucun modèle entraîné trouvé sur le disque pour '{tag}'.")

        if requested_version == "v2_tfidf":
            if not v2_info.get("ready_full"):
                raise FileNotFoundError(
                    f"Modèle V2 + TF-IDF introuvable sur le disque pour '{tag}'. "
                    f"Copiez colstm_v2_{tag}_best.pt, vocab_v2_{tag}.pt et tfidf_v2_{tag}.joblib dans {NOTRANS_DIR} puis cliquez sur Recharger."
                )
            return "v2_tfidf"

        if requested_version == "v2_only":
            if not v2_info.get("ready_neural"):
                raise FileNotFoundError(f"Modèle V2 seul introuvable sur le disque pour '{tag}'.")
            return "v2_only"

        if requested_version == "v1":
            if not v1_info.get("ready"):
                raise FileNotFoundError(f"Modèle V1 introuvable sur le disque pour '{tag}'.")
            return "v1"

        raise ValueError(f"Version inconnue : {requested_version}")

    def predict(
        self,
        text: str,
        domain: str,
        regime: str = "separate",
        version: str = "auto",
        neutral_margin: float = 0.05,
    ) -> Dict[str, Any]:
        domain = domain.upper().strip()
        if domain not in SUPPORTED_DOMAINS:
            raise ValueError(f"Domaine non supporté : {domain}. Domaines valides : {SUPPORTED_DOMAINS}")
        if regime not in ("separate", "concat_80k"):
            raise ValueError("Le régime doit être 'separate' ou 'concat_80k'.")
        text_clean_in = str(text or "").strip()
        if not text_clean_in:
            raise ValueError("Veuillez saisir un texte à analyser.")

        tag = REGIME_TAGS[(regime, domain)]
        resolved = self._resolve_version(tag, version)
        t0 = time.perf_counter()

        neural_prob: float
        tfidf_prob: Optional[float] = None
        ensemble_w: Optional[float] = None
        final_prob_pos: float
        threshold: float
        tokens: List[str]
        attn_weights_list: List[float]
        model_label: str

        if resolved in ("v2_tfidf", "v2_only"):
            model_v2, vocab, tfidf_bundle = self._load_v2(tag)
            max_len = DOMAIN_MAX_LEN["80k"] if regime == "concat_80k" else DOMAIN_MAX_LEN[domain]
            tokens, clean_str = preprocess_v2(text_clean_in, max_len=max_len)
            w_ids, c_ids = encode_v2(tokens, clean_str, vocab, max_len=max_len)
            xw = torch.tensor([w_ids], dtype=torch.long, device=self.device)
            xc = torch.tensor([c_ids], dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits, attn = model_v2(xw, xc, return_attention=True)
                neural_prob = float(torch.sigmoid(logits).item())
                attn_weights_list = attn[0, : len(tokens)].cpu().numpy().tolist() if tokens else []

            params = self._v2_params.get(f"{regime}:{domain}", {"w": 0.60, "threshold": 0.50})
            if resolved == "v2_tfidf" and tfidf_bundle is not None:
                feats, clf = tfidf_bundle
                tfidf_prob = float(clf.predict_proba(feats.transform([clean_str]))[0, 1])
                ensemble_w = float(params["w"])
                threshold = float(params["threshold"])
                final_prob_pos = ensemble_w * neural_prob + (1.0 - ensemble_w) * tfidf_prob
                model_label = f"CO-LSTM V2 + TF-IDF ({'80k Concaténé' if regime == 'concat_80k' else domain})"
            else:
                threshold = 0.50
                final_prob_pos = neural_prob
                model_label = f"CO-LSTM V2 Seul ({'80k Concaténé' if regime == 'concat_80k' else domain})"
        else:
            model_v1, vocab = self._load_v1(tag)
            tokens = preprocess_v1(text_clean_in, max_len=MAX_LEN_V1)
            ids = encode_v1(tokens, vocab, max_len=MAX_LEN_V1)
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits, attn = model_v1(x, return_attention=True)
                neural_prob = float(torch.sigmoid(logits).item())
                attn_weights_list = attn[0, : len(tokens)].cpu().numpy().tolist() if tokens else []
            threshold = float(self._v1_thresholds.get(f"{regime}:{domain}", 0.50))
            final_prob_pos = neural_prob
            model_label = f"CO-LSTM V1 Sans Transformer ({'80k Concaténé' if regime == 'concat_80k' else domain})"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        prob_pos = max(0.0, min(1.0, final_prob_pos))
        prob_neg = max(0.0, min(1.0, 1.0 - prob_pos))

        dist_from_thresh = abs(prob_pos - threshold)
        margin = max(0.0, min(0.15, float(neutral_margin)))
        is_borderline_neutral = margin > 0.0 and dist_from_thresh <= margin

        if is_borderline_neutral:
            sentiment = "Neutral"
            neutral_score = max(0.0, 1.0 - (dist_from_thresh / max(margin, 1e-6)))
            confidence = round(max(prob_pos, prob_neg), 4)
        elif prob_pos >= threshold:
            sentiment = "Positive"
            neutral_score = 0.0
            confidence = round(prob_pos, 4)
        else:
            sentiment = "Negative"
            neutral_score = 0.0
            confidence = round(prob_neg, 4)

        token_attributions = [
            {"token": tok, "weight": round(float(w), 4), "in_vocab": tok in vocab}
            for tok, w in zip(tokens, attn_weights_list)
        ]
        top_tokens = sorted(token_attributions, key=lambda item: item["weight"], reverse=True)[:10]

        return {
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "text": text_clean_in,
            "domain": domain,
            "regime": regime,
            "regime_label": "Concaténé (80k)" if regime == "concat_80k" else f"Séparé ({domain})",
            "model_version": resolved,
            "model_label": model_label,
            "sentiment": sentiment,
            "binary_decision": "Positive" if prob_pos >= threshold else "Negative",
            "is_borderline_neutral": is_borderline_neutral,
            "confidence": round(confidence * 100.0, 2),
            "threshold": round(threshold, 4),
            "probabilities": {
                "positive": round(prob_pos * 100.0, 2),
                "negative": round(prob_neg * 100.0, 2),
                "neutral": round(neutral_score * 100.0, 2),
            },
            "components": {
                "neural_prob": round(neural_prob * 100.0, 2),
                "tfidf_prob": round(tfidf_prob * 100.0, 2) if tfidf_prob is not None else None,
                "ensemble_w": ensemble_w,
            },
            "tokens_count": len(tokens),
            "oov_count": sum(1 for t in token_attributions if not t["in_vocab"]),
            "top_attention_tokens": top_tokens,
            "latency_ms": latency_ms,
        }


class HistoryStore:
    """Thread-safe persistent JSON store for real inference history."""

    def __init__(self, path: Path = HISTORY_FILE, max_items: int = 500) -> None:
        self.path = path
        self.max_items = max_items
        self._lock = threading.Lock()
        self._items: List[Dict[str, Any]] = self._load()

    def _load(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._items, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, record: Dict[str, Any]) -> None:
        with self._lock:
            self._items.insert(0, record)
            if len(self._items) > self.max_items:
                self._items = self._items[: self.max_items]
            self._save()

    def list(
        self,
        domain: Optional[str] = None,
        sentiment: Optional[str] = None,
        regime: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            out = list(self._items)
        if domain and domain.upper() != "ALL":
            out = [x for x in out if x.get("domain") == domain.upper()]
        if sentiment and sentiment.lower() != "all":
            out = [x for x in out if str(x.get("sentiment", "")).lower() == sentiment.lower()]
        if regime and regime.lower() != "all":
            out = [x for x in out if x.get("regime") == regime]
        if query:
            q = query.lower().strip()
            out = [x for x in out if q in str(x.get("text", "")).lower()]
        return out[:limit]

    def delete(self, item_id: str) -> bool:
        with self._lock:
            before = len(self._items)
            self._items = [x for x in self._items if x.get("id") != item_id]
            changed = len(self._items) != before
            if changed:
                self._save()
            return changed

    def clear(self) -> None:
        with self._lock:
            self._items = []
            self._save()

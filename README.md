# CO-LSTM — Analyse de Sentiments Multi-Domaines (100 % Sans Transformer)

Interface web interactive **Dark AI / Neural Intelligence** conçue pour tester et démontrer les modèles **CO-LSTM V2 + TF-IDF** (et **CO-LSTM V1**) sur quatre domaines en régimes **Séparé** et **Concaténé (80k)**, développée selon une contrainte stricte **100 % sans Transformer** à partir de l'article de référence *Behera et al. (2021)*.

---

## Architecture du projet

- **`backend/`** (FastAPI + PyTorch + scikit-learn) :
  - `main.py` : API REST (`/api/status`, `/api/dashboard`, `/api/metrics`, `/api/predict`, `/api/compare-regimes`, `/api/evaluate-batch`, `/api/history`, `/api/models/reload`).
  - `architectures.py` : implémentations PyTorch exactes de `CoLSTMNoTransformerV2` (**864D** : GloVe Twitter 200D + Word2Vec CBOW 100D + Char-CNN 96D + Conv1D masquée `LayerNorm` + Bi-LSTM résiduel 2 couches + Triple Pooling) et `CoLSTMNoTransformerAug` (V1).
  - `preprocessing.py` : prétraitement V2 polarité-sensible (`split_hashtags_and_caps`, protection de 26 mots de négation/contraste, `DOMAIN_MAX_LEN` adaptatif `64 / 80 / 128 / 160`) et V1.
  - `inference.py` : chargement des checkpoints `.pt`/`.zip` et vectoriseurs TF-IDF `.joblib`, inférence en direct avec poids d'attention par token et gestion de l'historique.
  - `metrics_loader.py` : chargement des métriques réelles issues des fichiers CSV d'évaluation.
- **`frontend/`** (HTML / CSS / JavaScript modulaire + Chart.js) :
  - **Dashboard** : KPIs réels, comparaison par domaine et suivi des prédictions.
  - **Sentiment Analyzer** : comparaison côte à côte **Modèle Séparé vs Modèle Concaténé (80k)**, saisie libre, import de lots `.txt`/`.csv`, barres de probabilités, seuil calibré $\tau$ et visualisation de l'Attention Bi-LSTM.
  - **Model Performance** : métriques complètes (`Accuracy`, `Balanced Acc`, `F1-Macro`, `MCC`, `AUC-ROC`, `PR-AUC`, `Seuil`, `w*`), matrices de confusion (test V1 & évaluation live par lot) et galerie des graphiques.
  - **History** : historique filtrable, recherche et export CSV.
- **`exemples_test_80_avis.csv`** : jeu de test équilibré de 80 avis (10 Positifs + 10 Négatifs pour chacun des 4 domaines : `AIRLINE`, `GOP`, `IMDB`, `TECH_ENTITY`).
- **`lancer_dashboard.bat`** : script de démarrage rapide sur `http://127.0.0.1:8000`.

---

## Résultats clés (100 % Sans Transformer)

| Domaine | Article (Réf.) | Original Séparé | V1 Séparé | V2+TF-IDF (80k) | V2+TF-IDF (Séparé) |
|---|---|---|---|---|---|
| **AIRLINE** | 94,96 % | 90,87 % | 92,23 % | 92,72 % | **93,73 %** |
| **GOP** | 90,45 % | 85,68 % | 84,31 % | 86,11 % | **86,27 %** |
| **IMDB** | 83,13 % | 77,31 % | 88,49 % | 88,61 % | **90,23 %** |
| **TECH_ENTITY** | 86,43 %* | 93,68 % | 94,73 % | 93,96 % | **95,02 %** |
| **Moyenne globale** | **88,74 %** | **86,89 %** | **89,94 %** | **90,35 %** | **91,31 %** |

---

## Installation et lancement

```bash
pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Ouvrez ensuite `http://127.0.0.1:8000` dans votre navigateur (ou double-cliquez sur `lancer_dashboard.bat` sous Windows).

> **Note sur les checkpoints lourds :** placez les poids entraînés (`colstm_v2_*_best.zip`/`.pt`, `vocab_v2_*.zip`/`.pt`, `tfidf_v2_*.joblib`) et les CSV de résultats dans `../resultas des modéles/notransformers/` et les graphiques dans `../rapport_assets/`.

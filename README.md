# GeoLifeCLEF 2025 — Groupe 2

Prédiction d'espèces végétales à partir de données satellitaires et environnementales en Europe.
Challenge Kaggle MIASHS 2026 : [Le Challenge Deep Learning MIASHS 2026](https://www.kaggle.com/competitions/le-challenge-deep-learning-miashs-2026/overview)

**Score validation (val F1) : ~0.32** | Baseline Kaggle : ~0.15

---

## Structure du projet

```
├── partie1/          # Modèle de prédiction (ModelV12)
├── partie2/          # Explicabilité multimodale
└── partie3/          # Interface LLM + carte interactive
    ├── static/       # Frontend (HTML, CSS, JS)
    └── skills/       # Procédures LLM en Markdown
```

---

## Partie 1 — Modèle de prédiction

### Architecture : ModelV12 (EfficientNet-B0 + TCN + TabEncoder)

Le modèle prédit quelles espèces végétales sont présentes sur un site géographique européen à partir de 3 modalités :

| Modalité | Données | Dimensions |
|---|---|---|
| **Sentinel-2** | Image satellite récente | 64×64 pixels, 4 bandes (RGB + NIR) |
| **Landsat** | Séries temporelles 21 ans | 6 bandes, 84 pas de temps |
| **Tabulaire** | Variables environnementales | 64 variables (Bioclim19, SoilGrids, élévation, couverture du sol) |

**Tâche** : classification multi-label sur 5 016 espèces végétales
**Métrique** : F1 score moyenné par site (sample-averaged F1)
**Dataset** : ~88 987 surveys en Europe | Val set spatial : ~20 259 surveys

### Pipeline d'entraînement (3 étapes)

```
Stage 1 : Entraînement sur PA (Presence-Absence) uniquement
Stage 2 : Pseudo-labels PO (Presence-Only) + fine-tune
Stage 3 : Re-fine-tune PA + post-processing voisinage (KD-tree, ~20km)
```

### Fichiers

| Fichier | Rôle |
|---|---|
| `model_final.py` | Pipeline complet — modèle, entraînement, inférence |
| `inference_v2.py` | Génération des prédictions sur le test set |

### Lancement

```bash
# Entraînement complet
CUDA_VISIBLE_DEVICES=1 python model_final.py --all --epochs 30 --epochs-ft 10 --epochs-refit 5

# Prédiction
CUDA_VISIBLE_DEVICES=1 python model_final.py --predict
```

---

## Partie 2 — Explicabilité multimodale

### Ce qu'on calcule

Pour chaque survey du val set :
- **Score d'ablation par modalité** : importance de Sentinel, Landsat et Tabulaire (tab_imp, landsat_imp, sentinel_imp)
- **Espèces prédites** : top predictions du modèle (species_ids)
- **F1 par survey** : performance locale du modèle

### Méthodes utilisées

- **Ablation** : retrait d'une modalité, mesure de la chute de F1
- **Permutation importance** : permutation des features tabulaires
- **Grad-CAM** : heatmaps sur les images Sentinel (calculé mais non intégré dans l'interface)

### Fichiers

| Fichier | Rôle |
|---|---|
| `explainability_v12.py` | Calcul SHAP, ablation, Grad-CAM |
| `precalcul.py` | Génère `val_explainability_df.parquet` |

### Output

`val_explainability_df.parquet` — 20 259 lignes × 15 colonnes :

```
surveyId, lat, lon, region, country,
true_species, top_predicted, n_true, n_pred, n_correct,
f1_score, confidence, tab_imp, landsat_imp, sentinel_imp
```

### Lancement

```bash
# Sur rtx4 (nécessite le checkpoint model_stage1.pt)
python precalcul.py
```

---

## Partie 3 — Interface LLM

### Architecture

```
Navigateur
    ├── Carte Leaflet (20 259 surveys colorés F1)
    └── Chat WebSocket
              ↓
         app.py (FastAPI)
              ↓
         agent.py (SYSTEM_PROMPT + 8 outils)
              ↓
         provider.py (boucle tool-calling)
              ↓
         Mistral Large API ←→ mcp_server.py (lit le parquet)
```

### Fichiers

| Fichier | Rôle |
|---|---|
| `app.py` | Serveur FastAPI — REST API + WebSocket chat |
| `agent.py` | SYSTEM_PROMPT, définition des outils, anti-hallucination |
| `provider.py` | Abstraction LLM — boucle tool-calling (Mistral/Claude/Ollama) |
| `mcp_server.py` | 8 outils FastMCP qui lisent le parquet |
| `skills.py` | Détection d'intention par mots-clés |
| `skills/*.md` | 5 procédures que le LLM suit pour les questions complexes |
| `bot.py` | Bot Discord (même provider.py) |
| `static/` | Frontend : carte Leaflet + chat WebSocket |

### Les 8 outils MCP

| Outil | Description |
|---|---|
| `get_statistics` | F1 moyen/médian global ou par région/pays |
| `get_difficult_surveys` | Top K surveys les plus difficiles |
| `get_modal_importance` | Importance tab/landsat/sentinel |
| `get_disagreement` | Sites où les modalités divergent |
| `list_available_filters` | Régions et pays disponibles |
| `get_survey_by_gps` | Surveys les plus proches d'un point GPS |
| `explain_survey_ecology` | Explication détaillée d'un survey par ID |
| `load_skill` | Charge une procédure `.md` |

### Flux d'une question

```
1. Utilisateur : "Performances en zone ALPINE ?"
2. skills.py détecte → skill "regional_analyst" (score mots-clés ≥ 2)
3. tool_choice="any" → Mistral obligé d'appeler un outil
4. Mistral choisit get_statistics(region="ALPINE") → F1 moyen = 0.28
5. Mistral choisit get_modal_importance(region="ALPINE") → Landsat domine
6. Mistral génère la réponse finale en Markdown
7. WebSocket → chat.js affiche formaté
```

### Lancement local

```bash
# Prérequis : Python 3.10+
cd partie3
python -m venv venv
venv/bin/pip install fastapi "uvicorn[standard]" aiofiles pandas pyarrow numpy mistralai anthropic openai "mcp[cli]"

# Copier le parquet dans partie3/
cp /chemin/vers/val_explainability_df.parquet .

# Lancer
PROVIDER=mistral MISTRAL_API_KEY=<votre_clé> \
venv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8501 --reload
```

Ouvrir : http://localhost:8501

### Changer de provider LLM

```bash
# Claude (Anthropic)
PROVIDER=claude ANTHROPIC_API_KEY=<clé> venv/bin/python -m uvicorn app:app --port 8501

# Ollama (local, sans clé)
ollama pull llama3
PROVIDER=ollama venv/bin/python -m uvicorn app:app --port 8501
```

---

## Perspectives

1. **Grad-CAM dans le chat** : intégrer les heatmaps pixel par pixel dans l'interface pour expliquer sur quoi le modèle se focalise dans l'image Sentinel
2. **Annotation des séries temporelles Landsat** : détecter les anomalies (nuages, saisonnalité) pour expliquer pourquoi le modèle réussit ou échoue sur un site

---

## Équipe

Groupe 2 — MIASHS 2026

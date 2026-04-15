# -*- coding: utf-8 -*-
"""
GeoLifeCLEF 2025 — Serveur MCP (Partie 3)
==========================================
Serveur FastMCP exposant les outils d'analyse du val set.
Lit val_explainability_df.parquet (pré-calculé par challenge_grp2).

Double usage :
  1. Serveur MCP stdio   → python mcp_server.py  (pour Claude Desktop / tout client MCP)
  2. Import direct       → from mcp_server import get_statistics, ...  (pour agent.py)

Lancement serveur :
    python /home/grp2/alvin/mcp_server.py
"""

import json
import os
import numpy as np
import pandas as pd
from mcp.server.fastmcp import FastMCP

# ── Dictionnaires d'interprétation écologique ─────────────────────────────────
_MODAL_ECOLOGY = {
    "tabular": {
        "label": "Variables environnementales statiques (climat / sol / terrain)",
        "high": (
            "Le site a des caractéristiques abiotiques très distinctives : altitude, "
            "type de sol, régime hydrique ou gradient climatique marqué. "
            "Ces variables statiques (Bioclim, SoilGrids, empreinte humaine) expliquent "
            "l'essentiel de la composition floristique."
        ),
        "low": (
            "Les variables statiques contribuent peu : le site est dans une zone "
            "climatiquement homogène ou le signal est dominé par la dynamique temporelle."
        ),
    },
    "landsat": {
        "label": "Séries temporelles Landsat (21 ans, 6 bandes spectrales)",
        "high": (
            "La phénologie végétale à long terme est déterminante : cycles de croissance, "
            "perturbations passées (feux, coupes forestières), succession végétale. "
            "Le NIR et le SWIR indiquent la biomasse et l'humidité du couvert sur 21 ans."
        ),
        "low": (
            "L'historique temporel apporte peu : végétation stable ou signal brouillé "
            "par les nuages / variations inter-annuelles faibles."
        ),
    },
    "sentinel": {
        "label": "Image Sentinel-2 récente (64×64 px, 4 bandes : RGB + NIR)",
        "high": (
            "La structure actuelle du couvert végétal est décisive. "
            "NIR élevé → forte présence de végétation photosynthétiquement active. "
            "Canal bleu élevé → présence d'eau ou sol nu. "
            "NDVI = (NIR-Rouge)/(NIR+Rouge) élevé → forêt dense ou prairie productive."
        ),
        "low": (
            "L'image satellitaire récente apporte peu : couverture nuageuse, "
            "végétation homogène à grande échelle, ou site dominé par des facteurs climatiques."
        ),
    },
}

_REGION_ECOLOGY = {
    "ALPINE": (
        "Zone alpine : prairies subalpines, pelouses d'altitude, forêts de conifères "
        "(épicéas, mélèzes). Fort gradient altitudinal, sol acide, neige persistante. "
        "Richesse spécifique modérée mais très spécialisée."
    ),
    "ATLANTIC": (
        "Zone atlantique : influence océanique, hivers doux et humides, précipitations régulières. "
        "Landes à bruyères, forêts de feuillus (chênes, hêtres), prairies humides."
    ),
    "MEDITERRANEAN": (
        "Zone méditerranéenne : sécheresse estivale marquée, garrigues, maquis, chênes verts. "
        "Très haute richesse spécifique mais nombreuses espèces rares et endémiques, "
        "ce qui rend la prédiction difficile."
    ),
    "CONTINENTAL": (
        "Zone continentale : étés chauds, hivers froids, forêts mixtes de feuillus, "
        "steppes et prairies. Gradient thermique annuel marqué."
    ),
    "BOREAL": (
        "Zone boréale : taïga, forêts denses de conifères, faible diversité spécifique. "
        "Signal Landsat fort pour la phénologie (débourrement printanier net)."
    ),
    "PANNONIAN": (
        "Zone pannonienne : steppes et prairies continentales, sol fertile, "
        "climat semi-aride avec influence continentale forte."
    ),
    "STEPPIC": (
        "Zone steppique : végétation xérophile, forte aridité, sol souvent salin ou calcaire."
    ),
    "BLACK SEA": (
        "Zone mer Noire : influences continentale et méditerranéenne mélangées, "
        "forêts mixtes et zones humides côtières."
    ),
}

# ── Chemin du parquet pré-calculé ────────────────────────────────────────────
# Cherche d'abord dans le même dossier que ce fichier, sinon chemin rtx4
_LOCAL_PARQUET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "val_explainability_df.parquet")
EXPLAIN_DF_PATH = (
    os.environ.get("EXPLAIN_DF_PATH")
    or (_LOCAL_PARQUET if os.path.exists(_LOCAL_PARQUET) else None)
    or "/home/grp2/challenge_grp2/checkpoints_v12/val_explainability_df.parquet"
)

mcp = FastMCP("GLC25-Explainability")

# ── Chargement paresseux ──────────────────────────────────────────────────────
_df = None

def _get_df() -> pd.DataFrame:
    global _df
    if _df is None:
        if not os.path.exists(EXPLAIN_DF_PATH):
            raise FileNotFoundError(
                f"Fichier introuvable : {EXPLAIN_DF_PATH}\n"
                "Lancer d'abord precompute_explainability.py (challenge_grp2)."
            )
        _df = pd.read_parquet(EXPLAIN_DF_PATH)
    return _df


def _apply_filters(df: pd.DataFrame, region=None, country=None,
                   min_f1=None, max_f1=None,
                   lat_min=None, lat_max=None,
                   lon_min=None, lon_max=None) -> pd.DataFrame:
    if region:
        df = df[df["region"].str.upper() == region.upper()]
    if country:
        df = df[df["country"].str.lower() == country.lower()]
    if min_f1 is not None:
        df = df[df["f1_score"] >= float(min_f1)]
    if max_f1 is not None:
        df = df[df["f1_score"] <= float(max_f1)]
    if lat_min is not None:
        df = df[df["lat"] >= float(lat_min)]
    if lat_max is not None:
        df = df[df["lat"] <= float(lat_max)]
    if lon_min is not None:
        df = df[df["lon"] >= float(lon_min)]
    if lon_max is not None:
        df = df[df["lon"] <= float(lon_max)]
    return df


# ============================================================================
# OUTIL 1 — Statistiques globales
# ============================================================================
@mcp.tool()
def get_statistics(
    region: str | None = None,
    country: str | None = None,
    min_f1: float | None = None,
    max_f1: float | None = None,
) -> dict:
    """
    Statistiques globales sur les surveys de validation.
    Retourne F1 moyen/médiane, nb surveys, importance moyenne de chaque modalité
    (tabulaire, Landsat, Sentinel), et les 10 espèces les plus souvent ratées.

    Filtres optionnels : region (ex: ALPINE, CONTINENTAL, MEDITERRANEAN),
    country (ex: France, Germany), min_f1, max_f1.
    """
    df = _apply_filters(_get_df(), region=region, country=country,
                        min_f1=min_f1, max_f1=max_f1)
    if len(df) == 0:
        return {"error": "Aucun survey correspondant aux filtres."}

    missed: dict[int, int] = {}
    for _, row in df.iterrows():
        true_set = set(row["true_species"])
        pred_set = set(row["top_predicted"])
        for sp in true_set - pred_set:
            missed[sp] = missed.get(sp, 0) + 1
    top_missed = sorted(missed.items(), key=lambda x: x[1], reverse=True)[:10]

    return {
        "n_surveys":      int(len(df)),
        "f1_mean":        round(float(df["f1_score"].mean()), 4),
        "f1_median":      round(float(df["f1_score"].median()), 4),
        "confidence_mean": round(float(df["confidence"].mean()), 4),
        "modal_importance": {
            "tabular":  round(float(df["tab_imp"].mean()), 4),
            "landsat":  round(float(df["landsat_imp"].mean()), 4),
            "sentinel": round(float(df["sentinel_imp"].mean()), 4),
        },
        "top_missed_species": [
            {"species_id": sp, "n_missed": n} for sp, n in top_missed
        ],
    }


# ============================================================================
# OUTIL 2 — Surveys difficiles
# ============================================================================
@mcp.tool()
def get_difficult_surveys(
    region: str | None = None,
    country: str | None = None,
    min_f1: float | None = None,
    max_f1: float | None = None,
    lat_min: float | None = None,
    lat_max: float | None = None,
    lon_min: float | None = None,
    lon_max: float | None = None,
    top_k: int = 10,
) -> dict:
    """
    Retourne les surveys avec le F1 le plus bas (cas les plus difficiles).
    Utile pour identifier les zones géographiques problématiques.

    Filtres : region, country, min_f1, max_f1, lat_min/max, lon_min/max, top_k.
    """
    df = _apply_filters(_get_df(), region=region, country=country,
                        min_f1=min_f1, max_f1=max_f1,
                        lat_min=lat_min, lat_max=lat_max,
                        lon_min=lon_min, lon_max=lon_max)
    if len(df) == 0:
        return {"error": "Aucun survey correspondant."}

    hard = df.nsmallest(top_k, "f1_score")
    return {
        "n_total_filtered": int(len(df)),
        "surveys": [
            {
                "surveyId":      int(r["surveyId"]),
                "region":        r["region"],
                "country":       r["country"],
                "lat":           round(float(r["lat"]), 4),
                "lon":           round(float(r["lon"]), 4),
                "f1_score":      round(float(r["f1_score"]), 4),
                "n_true":        int(r["n_true"]),
                "n_pred":        int(r["n_pred"]),
                "n_correct":     int(r["n_correct"]),
                "confidence":    round(float(r["confidence"]), 4),
                "top_predicted": [int(x) for x in list(r["top_predicted"])[:5]],
            }
            for _, r in hard.iterrows()
        ],
    }


# ============================================================================
# OUTIL 3 — Importance des modalités
# ============================================================================
@mcp.tool()
def get_modal_importance(
    region: str | None = None,
    country: str | None = None,
    min_f1: float | None = None,
    max_f1: float | None = None,
) -> dict:
    """
    Quelle modalité (tabulaire/Landsat/Sentinel) est la plus importante
    pour les prédictions ? Calculé par ablation (drop de probabilité
    quand on met à zéro chaque modalité).

    Retourne aussi la comparaison par région si aucun filtre région n'est précisé.
    """
    df = _apply_filters(_get_df(), region=region, country=country,
                        min_f1=min_f1, max_f1=max_f1)
    if len(df) == 0:
        return {"error": "Aucun survey correspondant."}

    tab_m = float(df["tab_imp"].mean())
    ls_m  = float(df["landsat_imp"].mean())
    sen_m = float(df["sentinel_imp"].mean())
    total = tab_m + ls_m + sen_m + 1e-9

    dominant = max(
        [("tabular", tab_m), ("landsat", ls_m), ("sentinel", sen_m)],
        key=lambda x: x[1]
    )[0]

    by_region = {}
    if region is None:
        for reg, sub in df.groupby("region"):
            by_region[reg] = {
                "tabular":  round(float(sub["tab_imp"].mean()), 4),
                "landsat":  round(float(sub["landsat_imp"].mean()), 4),
                "sentinel": round(float(sub["sentinel_imp"].mean()), 4),
                "n":        int(len(sub)),
            }

    return {
        "n_surveys":         int(len(df)),
        "dominant_modality": dominant,
        "importance": {
            "tabular":  round(tab_m, 4),
            "landsat":  round(ls_m, 4),
            "sentinel": round(sen_m, 4),
        },
        "importance_pct": {
            "tabular":  round(tab_m / total * 100, 1),
            "landsat":  round(ls_m / total * 100, 1),
            "sentinel": round(sen_m / total * 100, 1),
        },
        "by_region": by_region,
    }


# ============================================================================
# OUTIL 4 — Désaccord entre modalités
# ============================================================================
@mcp.tool()
def get_disagreement(
    region: str | None = None,
    country: str | None = None,
    top_k: int = 10,
) -> dict:
    """
    Surveys où le modèle est le plus incertain / incohérent entre modalités.
    Score de désaccord = écart-type des importances tab/Landsat/Sentinel.
    Un fort désaccord signifie que les modalités ne s'accordent pas → prédiction peu fiable.
    """
    df = _apply_filters(_get_df(), region=region, country=country).copy()
    if len(df) == 0:
        return {"error": "Aucun survey correspondant."}

    df["disagreement"] = df[["tab_imp", "landsat_imp", "sentinel_imp"]].std(axis=1)
    top = df.nlargest(top_k, "disagreement")

    return {
        "n_surveys":         int(len(df)),
        "disagreement_mean": round(float(df["disagreement"].mean()), 4),
        "disagreement_p90":  round(float(df["disagreement"].quantile(0.9)), 4),
        "most_uncertain": [
            {
                "surveyId":     int(r["surveyId"]),
                "region":       r["region"],
                "country":      r["country"],
                "f1_score":     round(float(r["f1_score"]), 4),
                "disagreement": round(float(r["disagreement"]), 4),
                "tab_imp":      round(float(r["tab_imp"]), 4),
                "landsat_imp":  round(float(r["landsat_imp"]), 4),
                "sentinel_imp": round(float(r["sentinel_imp"]), 4),
            }
            for _, r in top.iterrows()
        ],
    }


# ============================================================================
# OUTIL 5 — Filtres disponibles
# ============================================================================
@mcp.tool()
def list_available_filters() -> dict:
    """
    Liste toutes les valeurs disponibles pour les filtres region et country,
    avec le nombre de surveys par groupe.
    À appeler en premier pour connaître les valeurs exactes à utiliser.
    """
    df = _get_df()
    regions   = df.groupby("region").size().sort_values(ascending=False).to_dict()
    countries = df.groupby("country").size().sort_values(ascending=False).head(20).to_dict()
    return {
        "total_surveys":  int(len(df)),
        "f1_global_mean": round(float(df["f1_score"].mean()), 4),
        "regions":   {k: int(v) for k, v in regions.items()},
        "countries": {k: int(v) for k, v in countries.items()},
    }


# ============================================================================
# OUTIL 6 — Recherche par coordonnées GPS
# ============================================================================
@mcp.tool()
def get_survey_by_gps(
    lat: float,
    lon: float,
    top_k: int = 3,
) -> dict:
    """
    Trouve les surveys les plus proches de coordonnées GPS données.
    À appeler quand l'utilisateur mentionne sa position, une ville,
    ou demande les espèces végétales autour de lui.
    Retourne surveyId, distance_km, f1_score, region, country,
    modal_importance et les 5 espèces les plus prédites.
    """
    df = _get_df().copy()

    # Distance haversine approchée (degrés → km)
    R = 111.0
    df["_dlat"] = (df["lat"] - lat) * R
    df["_dlon"] = (df["lon"] - lon) * R * np.cos(np.radians(lat))
    df["_dist_km"] = np.sqrt(df["_dlat"] ** 2 + df["_dlon"] ** 2)

    nearest = df.nsmallest(top_k, "_dist_km")

    # Avertissement si hors Europe (lat 35-72, lon -10 à 40)
    warning = None
    if not (35 <= lat <= 72 and -10 <= lon <= 40):
        warning = (
            "Coordonnées hors Europe — les surveys retournés peuvent être "
            "très éloignés et peu représentatifs."
        )

    surveys = []
    for _, r in nearest.iterrows():
        surveys.append({
            "surveyId":    int(r["surveyId"]),
            "distance_km": round(float(r["_dist_km"]), 1),
            "lat":         round(float(r["lat"]), 4),
            "lon":         round(float(r["lon"]), 4),
            "region":      r["region"],
            "country":     r["country"],
            "f1_score":    round(float(r["f1_score"]), 4),
            "confidence":  round(float(r["confidence"]), 4),
            "n_true":      int(r["n_true"]),
            "n_pred":      int(r["n_pred"]),
            "n_correct":   int(r["n_correct"]),
            "modal_importance": {
                "tabular":  round(float(r["tab_imp"]), 4),
                "landsat":  round(float(r["landsat_imp"]), 4),
                "sentinel": round(float(r["sentinel_imp"]), 4),
            },
            "top_predicted": [int(x) for x in list(r["top_predicted"])[:5]],
        })

    result = {"query": {"lat": lat, "lon": lon, "top_k": top_k}, "nearest_surveys": surveys}
    if warning:
        result["warning"] = warning
    return result


# ============================================================================
# OUTIL 7 — Interprétation écologique d'un survey
# ============================================================================
@mcp.tool()
def explain_survey_ecology(survey_id: int) -> dict:
    """
    Explique pourquoi le modèle réussit ou échoue sur un site donné,
    en termes écologiques : quelle modalité domine et ce que ça signifie
    (NIR/végétation, Landsat/phénologie, tabulaire/sol-climat),
    contexte biogéographique de la zone, niveau de performance.
    À appeler après get_survey_by_gps pour expliquer un site spécifique.
    """
    df = _get_df()
    row_df = df[df["surveyId"] == survey_id]
    if len(row_df) == 0:
        return {"error": f"Survey {survey_id} non trouvé dans le val set (20 259 surveys)."}

    r = row_df.iloc[0]
    f1      = float(r["f1_score"])
    tab_imp = float(r["tab_imp"])
    ls_imp  = float(r["landsat_imp"])
    sen_imp = float(r["sentinel_imp"])
    region  = str(r["region"]).upper()

    # Modalité dominante et secondaire
    imps      = {"tabular": tab_imp, "landsat": ls_imp, "sentinel": sen_imp}
    dominant  = max(imps, key=imps.get)
    secondary = sorted(imps, key=imps.get, reverse=True)[1]

    # Interprétation de la modalité dominante
    dom_level = "high" if imps[dominant] >= 0.35 else "low"
    dom_text  = _MODAL_ECOLOGY[dominant][dom_level]

    # Tier de performance
    n_true    = int(r["n_true"])
    n_pred    = int(r["n_pred"])
    n_correct = int(r["n_correct"])
    if f1 >= 0.5:
        tier = "bon"
        perf_note = (
            f"Le modèle réussit bien ce site (F1={f1:.2f}, au-dessus de la moyenne 0.32). "
            f"{n_correct}/{n_true} espèces vraies retrouvées sur {n_pred} prédites. "
            f"La modalité '{dominant}' explique principalement les prédictions correctes."
        )
    elif f1 >= 0.2:
        tier = "moyen"
        perf_note = (
            f"Performance proche de la moyenne (F1={f1:.2f}). "
            f"{n_correct}/{n_true} espèces vraies retrouvées sur {n_pred} prédites."
        )
    else:
        tier = "difficile"
        causes = []
        if region == "MEDITERRANEAN":
            causes.append("espèces rares ou endémiques sous-représentées à l'entraînement")
        if region == "ALPINE":
            causes.append("fort gradient altitudinal, transitions floristiques abruptes")
        if f1 == 0.0:
            causes.append("aucune espèce vraie retrouvée parmi les prédictions")
        causes_str = "; ".join(causes) if causes else "signal peu discriminant dans les données"
        perf_note = (
            f"Site difficile (F1={f1:.2f}, sous la moyenne 0.32). "
            f"Causes probables : {causes_str}. "
            f"{n_correct}/{n_true} espèces vraies retrouvées sur {n_pred} prédites."
        )

    # Contexte biogéographique
    region_text = _REGION_ECOLOGY.get(region, "Région non documentée dans l'interprétation écologique.")

    return {
        "surveyId": int(r["surveyId"]),
        "location": {
            "lat":            round(float(r["lat"]), 4),
            "lon":            round(float(r["lon"]), 4),
            "region":         region,
            "country":        str(r["country"]),
            "region_ecology": region_text,
        },
        "performance": {
            "f1_score":    round(f1, 4),
            "tier":        tier,
            "n_true":      n_true,
            "n_pred":      n_pred,
            "n_correct":   n_correct,
            "confidence":  round(float(r["confidence"]), 4),
            "interpretation": perf_note,
        },
        "modal_analysis": {
            "dominant":          dominant,
            "secondary":         secondary,
            "scores": {
                "tabular":  round(tab_imp, 4),
                "landsat":  round(ls_imp, 4),
                "sentinel": round(sen_imp, 4),
            },
            "dominant_label":   _MODAL_ECOLOGY[dominant]["label"],
            "dominant_ecology": dom_text,
            "sentinel_reading": _MODAL_ECOLOGY["sentinel"]["high"],
            "landsat_reading":  _MODAL_ECOLOGY["landsat"]["label"],
        },
        "top_predicted_species": [int(x) for x in list(r["top_predicted"])[:5]],
    }


# ============================================================================
# MAP pour agent.py (import direct, sans passer par le protocole stdio)
# ============================================================================
_SKILLS_DIR = os.path.join(os.path.dirname(__file__), "skills")

@mcp.tool()
def load_skill(skill_name: str) -> str:
    """
    Charge un fichier de skill Markdown qui décrit la séquence de raisonnement
    à suivre pour une tâche donnée. Appelle cet outil en PREMIER quand tu as
    besoin d'une procédure détaillée pour répondre à une question complexe.

    Skills disponibles :
    - local_expert        : espèces autour d'un point GPS
    - regional_analyst    : performances par région ou pays
    - performance_overview: bilan global du modèle
    - survey_detail       : explication d'un survey par ID
    - uncertainty_analysis: désaccord entre modalités

    Parameters
    ----------
    skill_name : str
        Nom du skill sans extension (ex: "regional_analyst")
    """
    path = os.path.join(_SKILLS_DIR, f"{skill_name}.md")
    if not os.path.exists(path):
        available = [f.replace(".md", "") for f in os.listdir(_SKILLS_DIR) if f.endswith(".md")]
        return json.dumps({"error": f"Skill '{skill_name}' introuvable. Disponibles : {available}"})
    with open(path, encoding="utf-8") as f:
        return f.read()


FUNCTION_MAP = {
    "get_statistics":         get_statistics,
    "get_difficult_surveys":  get_difficult_surveys,
    "get_modal_importance":   get_modal_importance,
    "get_disagreement":       get_disagreement,
    "list_available_filters": list_available_filters,
    "get_survey_by_gps":      get_survey_by_gps,
    "explain_survey_ecology": explain_survey_ecology,
    "load_skill":             load_skill,
}


def get_openai_tools() -> list:
    """
    Lit les outils enregistrés via @mcp.tool() dans FastMCP
    et les retourne au format Mistral/OpenAI.

    Avantage : si on ajoute un @mcp.tool() dans ce fichier,
    agent.py le voit automatiquement sans rien modifier.
    """
    tools = []
    try:
        for tool in mcp._tool_manager.list_tools():
            # FastMCP selon la version : inputSchema ou input_schema
            schema = (
                getattr(tool, "inputSchema", None)
                or getattr(tool, "input_schema", None)
                or {"type": "object", "properties": {}}
            )
            tools.append({
                "type": "function",
                "function": {
                    "name":        tool.name,
                    "description": tool.description or "",
                    "parameters":  schema,
                },
            })
    except Exception as e:
        print(f"[Warning] get_openai_tools() fallback manuel : {e}")
        # Fallback : liste minimale si l'API interne FastMCP change
        tools = [{"type": "function", "function": {"name": k, "description": "", "parameters": {"type": "object", "properties": {}}}}
                 for k in FUNCTION_MAP]
    return tools


if __name__ == "__main__":
    print("Démarrage serveur MCP GLC25 (stdio)...", flush=True)
    mcp.run(transport="stdio")

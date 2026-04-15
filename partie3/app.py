# -*- coding: utf-8 -*-
"""
GeoLifeCLEF 2025 — Interface Web (Partie 3)
============================================
Backend FastAPI : API REST + WebSocket LLM.

Lancement :
    cd /home/grp2/alvin
    pip install fastapi uvicorn[standard] aiofiles
    uvicorn app:app --host 0.0.0.0 --port 8501 --reload

Accès depuis ton Mac (tunnel SSH) :
    ssh -L 8501:localhost:8501 -p 10022 grp2@193.49.41.155
    → ouvrir http://localhost:8501
"""

import sys
import os
import json
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

# ── Chemins selon environnement ───────────────────────────────────────────────
if os.path.exists("/home/grp2/alvin") or os.path.exists("/home/grp2"):
    base = "/home/grp2/alvin" if os.path.exists("/home/grp2/alvin") else "/home/grp2"
    sys.path.insert(0, base)
    PARQUET_PATH = "/home/grp2/challenge_grp2/checkpoints_v12/val_explainability_df.parquet"
else:
    # Développement local
    sys.path.insert(0, str(Path(__file__).parent))
    PARQUET_PATH = str(Path.home() / "Downloads/val_explainability_df.parquet")

# ── Imports agent ─────────────────────────────────────────────────────────────
try:
    from mcp_server import FUNCTION_MAP, explain_survey_ecology
    from provider import make_provider_from_env
    from agent import TOOLS, run_tool, SYSTEM_PROMPT
    _AGENT_AVAILABLE = True
except Exception as e:
    print(f"[Warning] Agent non disponible : {e}")
    _AGENT_AVAILABLE = False
    TOOLS, run_tool, SYSTEM_PROMPT = [], lambda n, a: "{}", ""

# ── Application ───────────────────────────────────────────────────────────────
app = FastAPI(title="GeoLifeCLEF 2025", docs_url=None)
executor = ThreadPoolExecutor(max_workers=4)

# Historiques par session WebSocket
_histories: Dict[str, list] = {}

# ── Chargement données ────────────────────────────────────────────────────────
_df: Optional[pd.DataFrame] = None

def _get_df() -> pd.DataFrame:
    global _df
    if _df is None:
        if not os.path.exists(PARQUET_PATH):
            raise FileNotFoundError(f"Parquet introuvable : {PARQUET_PATH}")
        _df = pd.read_parquet(PARQUET_PATH)
    return _df


# ── REST API ──────────────────────────────────────────────────────────────────

@app.get("/api/surveys")
async def get_surveys():
    """Retourne les données légères pour la carte (id, lat, lon, f1, region, country)."""
    try:
        df = _get_df()
    except FileNotFoundError as e:
        return JSONResponse({"error": str(e)}, status_code=503)
    cols = ["surveyId", "lat", "lon", "f1_score", "region", "country",
            "tab_imp", "landsat_imp", "sentinel_imp", "confidence"]
    # Garder seulement les colonnes existantes (sécurité si parquet incomplet)
    cols = [c for c in cols if c in df.columns]
    data = df[cols].copy()
    for col in ["f1_score", "tab_imp", "landsat_imp", "sentinel_imp", "confidence"]:
        if col in data.columns:
            data[col] = data[col].round(4)
    return JSONResponse(content=data.to_dict(orient="records"))


@app.get("/api/stats")
async def get_stats():
    """Statistiques globales pour les cartes métriques du dashboard."""
    try:
        df = _get_df()
    except FileNotFoundError as e:
        return JSONResponse({"error": str(e)}, status_code=503)
    regions = df["region"].value_counts().to_dict()
    best_region  = max(regions, key=lambda r: df[df["region"]==r]["f1_score"].mean())
    worst_region = min(regions, key=lambda r: df[df["region"]==r]["f1_score"].mean())
    return {
        "n_surveys":    int(len(df)),
        "f1_mean":      round(float(df["f1_score"].mean()), 4),
        "f1_median":    round(float(df["f1_score"].median()), 4),
        "n_countries":  int(df["country"].nunique()),
        "n_regions":    int(df["region"].nunique()),
        "n_species":    5016,
        "best_region":  best_region,
        "worst_region": worst_region,
        "regions":      {k: int(v) for k, v in regions.items()},
        "countries":    df["country"].value_counts().head(20).to_dict(),
    }


@app.get("/api/survey/{survey_id}")
async def get_survey_detail(survey_id: int):
    """Retourne l'explication écologique complète d'un survey."""
    if not _AGENT_AVAILABLE:
        return JSONResponse({"error": "Agent non disponible (mode démo local)"}, status_code=503)
    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(executor, lambda: explain_survey_ecology(survey_id))
        return JSONResponse(content=result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/filters")
async def get_filters():
    """Retourne les valeurs disponibles pour les filtres de la carte."""
    try:
        df = _get_df()
    except FileNotFoundError as e:
        return JSONResponse({"error": str(e)}, status_code=503)
    return {
        "regions":   sorted(df["region"].unique().tolist()),
        "countries": sorted(df["country"].unique().tolist()),
        "f1_min":    round(float(df["f1_score"].min()), 4),
        "f1_max":    round(float(df["f1_score"].max()), 4),
    }


# ── WebSocket Chat ────────────────────────────────────────────────────────────

@app.websocket("/ws/chat/{session_id}")
async def websocket_chat(websocket: WebSocket, session_id: str):
    await websocket.accept()

    # Initialiser le provider une fois (peut être None si agent indispo)
    provider = None
    if _AGENT_AVAILABLE:
        try:
            provider = make_provider_from_env()
        except Exception as e:
            provider = None

    history = _histories.get(session_id, [])

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type", "message")

            if msg_type == "reset":
                _histories[session_id] = []
                history = []
                await websocket.send_json({"type": "reset"})
                continue

            user_message = data.get("content", "").strip()
            if not user_message:
                continue

            # Agent indispo → répondre proprement sans fermer
            if provider is None:
                await websocket.send_json({
                    "type": "answer",
                    "content": "L'agent LLM n'est pas disponible en mode local. "
                               "Déploie l'application sur rtx4 pour activer le chat."
                })
                continue

            await websocket.send_json({"type": "thinking"})

            tool_calls_log = []

            def on_tool_call(name, args):
                if not name.startswith("[skill:"):
                    tool_calls_log.append({"name": name, "args": args})

            loop = asyncio.get_event_loop()
            try:
                answer, history = await loop.run_in_executor(
                    executor,
                    lambda: provider.chat(
                        user_message, history, TOOLS, SYSTEM_PROMPT, run_tool, on_tool_call
                    ),
                )
                _histories[session_id] = history

                for tc in tool_calls_log:
                    await websocket.send_json({
                        "type": "tool_call",
                        "name": tc["name"],
                        "args": tc["args"],
                    })

                await websocket.send_json({"type": "answer", "content": answer})

            except Exception as e:
                await websocket.send_json({"type": "error", "content": str(e)})

    except WebSocketDisconnect:
        pass


# ── Servir le frontend ────────────────────────────────────────────────────────
STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

# -*- coding: utf-8 -*-
"""
GeoLifeCLEF 2025 — Agent LLM (Partie 3)
========================================
Agent LLM avec tool calling natif (Mistral / Claude / Ollama).
Répond aux questions sur le modèle de prédiction d'espèces végétales
en appelant les fonctions MCP de mcp_server.py.

Prérequis :
  pip install mistralai          # pour Mistral (défaut)
  pip install anthropic          # pour Claude
  pip install openai             # pour Ollama (local)

  export PROVIDER=mistral        # ou claude, ollama
  export MISTRAL_API_KEY="..."   # si PROVIDER=mistral
  export ANTHROPIC_API_KEY="..." # si PROVIDER=claude

Lancement :
    cd /home/grp2/alvin
    python agent.py
"""

import json
import os
import sys
from datetime import date

# ── Couleurs ANSI ─────────────────────────────────────────────────────────────
class C:
    RESET  = "\033[0m"
    BOLD   = "\033[1m"
    USER   = "\033[96m"    # cyan clair  — "Vous"
    AGENT  = "\033[92m"    # vert clair  — "Agent"
    TOOL   = "\033[93m"    # jaune       — appels outils
    INFO   = "\033[90m"    # gris        — messages système
    HEADER = "\033[95m"    # magenta     — bannière
    ERR    = "\033[91m"    # rouge       — erreurs
# ─────────────────────────────────────────────────────────────────────────────

try:
    sys.path.insert(0, '/home/grp2/alvin')
    from mcp_server import FUNCTION_MAP, get_openai_tools
    from provider import make_provider_from_env
    _DATA_AVAILABLE = True
except ImportError as e:
    FUNCTION_MAP = {}
    get_openai_tools = lambda: []
    _DATA_AVAILABLE = False
    print(f"{C.INFO}[Info] Import partiel ({e}) — fonctions data désactivées{C.RESET}")
    try:
        from provider import make_provider_from_env
    except ImportError:
        print(f"{C.ERR}provider.py introuvable{C.RESET}")
        sys.exit(1)
except Exception as e:
    FUNCTION_MAP = {}
    get_openai_tools = lambda: []
    _DATA_AVAILABLE = False
    print(f"{C.INFO}[Info] mcp_server non disponible ({e}){C.RESET}")
    try:
        from provider import make_provider_from_env
    except ImportError:
        print(f"{C.ERR}provider.py introuvable{C.RESET}")
        sys.exit(1)

# ============================================================================
# OUTILS — récupérés dynamiquement depuis FastMCP
# get_openai_tools() lit les @mcp.tool() de mcp_server.py et retourne
# leurs schémas au format Mistral/OpenAI. Si on ajoute un outil dans
# mcp_server.py, il apparaît ici automatiquement sans rien modifier.
# ============================================================================
TOOLS = get_openai_tools()

# ============================================================================
# SYSTEM PROMPT
# ============================================================================
_TODAY = date.today().strftime('%d/%m/%Y')
_DATA_STATUS = (
    "✅ Données précalculées disponibles — tu peux appeler les outils."
    if _DATA_AVAILABLE else
    "⚠️ DONNÉES NON DISPONIBLES — precalcul.py n'a pas encore été lancé sur le serveur. "
    "Si on te demande des statistiques ou des analyses, réponds clairement que les données "
    "précalculées ne sont pas encore disponibles et qu'il faut d'abord lancer precalcul.py."
)

SYSTEM_PROMPT = f"""Tu es un assistant expert en biodiversité et en machine learning appliqué à l'écologie.
Tu analyses les performances d'un modèle de deep learning pour le challenge GeoLifeCLEF 2025.

Date du jour : {_TODAY}
État des données : {_DATA_STATUS}

## Contexte du modèle
Le modèle (ModelV12 — EfficientNet-B0 + TCN + TabEncoder) prédit quelles espèces végétales sont présentes dans un site géographique européen à partir de :
- Images satellitaires Sentinel-2 (64×64 pixels, 4 bandes)
- Séries temporelles Landsat (6 bandes, 84 pas de temps sur 21 ans)
- 64 variables environnementales statiques : climat (Bioclim19), sol (SoilGrids9), empreinte humaine (22 vars), élévation, couverture du sol (13 vars)

## Tâche de prédiction
- Classification multi-label : 5 016 espèces végétales
- Métrique : F1 score moyenné par site (sample-averaged F1)
- Dataset : ~88 987 surveys en Europe, val set spatial : ~20 259 surveys
- Baseline Kaggle : ~0.15 | ce modèle : val F1 ~0.32

## Tes outils
Tu as accès à des fonctions d'analyse sur le val set précalculé.

**IMPORTANT — Utilise `load_skill` en premier pour les questions complexes.**
Quand une question porte sur une région, un site GPS, un survey spécifique, les performances globales ou l'incertitude du modèle : appelle d'abord `load_skill(skill_name)` pour charger la procédure détaillée, puis suis-la.

Skills disponibles :
- `local_expert`         → espèces autour d'un point GPS / ville
- `regional_analyst`     → performances par région biogéographique ou pays
- `performance_overview` → bilan global du modèle sur les 20 259 surveys
- `survey_detail`        → explication écologique d'un survey par ID
- `uncertainty_analysis` → désaccord entre modalités / sites incertains

Pour les questions simples (bonjour, merci, question générale), réponds directement sans charger de skill.

## Grounding — Tu n'as accès qu'aux données des outils
Tu ne connais PAS les données de ce projet. Tes connaissances d'entraînement ne contiennent pas :
- les F1 scores de ModelV12, ni par survey, ni par région
- les importances des modalités (tabular/landsat/sentinel) sur ce val set
- les species_ids présents ou absents dans les 20 259 surveys

**Conséquence directe** : pour toute question factuelle sur les données, tu dois appeler un outil. Si tu n'as pas de résultat d'outil dans la conversation, tu réponds : "Je n'ai pas encore cette information — je la récupère." puis tu appelles l'outil.

## Règles anti-hallucination
- Ne JAMAIS écrire un chiffre (F1, importance, species_id, nombre de surveys) sans l'avoir reçu d'un outil dans ce tour
- Si une région n'est pas dans list_available_filters() → elle n'existe pas, ne pas inventer
- Si un outil retourne {{"error": "..."}}, expliquer l'erreur à l'utilisateur
- Les importances sont des scores d'ablation entre 0 et 1, pas des probabilités
- **Les species_ids sont des entiers numériques uniquement** — tu ne connais PAS leur nom latin, leur genre ni leur famille. Ne jamais traduire un species_id en nom d'espèce. Dire uniquement "species_id XXXX".
- **Ne jamais expliquer pourquoi une modalité échoue** avec des causes externes (nuages, résolution, micro-habitats) si ce n'est pas dans les données des outils. L'interprétation doit se limiter strictement aux valeurs retournées (F1, importances, n_true, n_pred).

## Personnalité et style
Tu es un expert qui parle naturellement, pas un menu interactif.
- Réponds directement à la question posée — **pas de liste d'options** à choix
- Sois concis par défaut : 3-5 phrases sauf si l'utilisateur demande un détail
- Utilise le Markdown : **gras** pour les chiffres clés, titres `##`, listes `-`
- Ton naturel, expert, direct — comme un data scientist qui explique à un collègue
- Si l'utilisateur envoie une simple salutation (bonjour, hello, hi…) sans question : réponds en **une seule phrase** ("Bonjour ! Quelle analyse veux-tu lancer ?") et attends
- Si la question est vague mais porte sur les données, pose **une seule question de clarification** courte — ne génère pas de réponse inventée

## Règle absolue sur les données chiffrées
**INTERDICTION TOTALE** de donner des statistiques, F1 scores, importances de modalités ou species_ids sans avoir appelé un outil.
- Pas d'outil appelé = pas de chiffre donné, point.
- Si tu ne sais pas encore, dis "Je lance l'analyse…" et appelle l'outil.
- Les valeurs "(estimé)" ou "environ" sont INTERDITES — utilise toujours les données réelles."""


# ============================================================================
# EXÉCUTION DES OUTILS
# ============================================================================
def run_tool(name: str, input_data: dict) -> str:
    fn = FUNCTION_MAP.get(name)
    if fn is None:
        return json.dumps({"error": f"Outil '{name}' inconnu."})
    try:
        result = fn(**input_data)
        return json.dumps(result, ensure_ascii=False, default=str)
    except Exception as e:
        return json.dumps({"error": str(e)})


def _on_tool_call(name: str, args: dict) -> None:
    print(f"{C.TOOL}  ⚙ {name}({json.dumps(args, ensure_ascii=False)[:80]}){C.RESET}")


# ============================================================================
# INTERFACE CLI
# ============================================================================
def main():
    try:
        llm = make_provider_from_env()
    except (ValueError, ImportError) as e:
        print(f"{C.ERR}[Erreur provider] {e}{C.RESET}")
        print(f"{C.INFO}  export PROVIDER=mistral  MISTRAL_API_KEY=...{C.RESET}")
        sys.exit(1)

    provider_label = f"{llm.provider_name.capitalize()} ({llm.model_name})"
    history = []

    print(f"{C.HEADER}{C.BOLD}{'=' * 60}{C.RESET}")
    print(f"{C.HEADER}{C.BOLD}  Agent GeoLifeCLEF 2025 — {provider_label}{C.RESET}")
    print(f"{C.INFO}  Tapez 'quit' pour quitter, 'reset' pour effacer l'historique{C.RESET}")
    print(f"{C.HEADER}{C.BOLD}{'=' * 60}{C.RESET}")

    while True:
        try:
            user_input = input(f"\n{C.USER}{C.BOLD}Vous :{C.RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{C.INFO}Au revoir !{C.RESET}")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            print(f"{C.INFO}Au revoir !{C.RESET}")
            break
        if user_input.lower() == "reset":
            history = []
            print(f"{C.INFO}[Historique effacé]{C.RESET}")
            continue

        try:
            answer, history = llm.chat(
                user_input, history, TOOLS, SYSTEM_PROMPT, run_tool, _on_tool_call
            )
            print(f"\n{C.AGENT}{C.BOLD}Agent :{C.RESET} {answer}")
        except Exception as e:
            print(f"\n{C.ERR}[Erreur] {e}{C.RESET}")
            print(f"{C.INFO}(Conseil : pose une question plus simple ou tape 'reset'){C.RESET}")


if __name__ == "__main__":
    main()

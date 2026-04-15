# -*- coding: utf-8 -*-
"""
GeoLifeCLEF 2025 — Skills dynamiques (Partie 3)
================================================
Chaque skill = une séquence de raisonnement nommée, chargée dynamiquement
selon l'intention détectée dans le message utilisateur.

Le prof : "Au lieu d'un prompt géant qui contient tout, on charge dynamiquement
le skill qui correspond à la demande. Le LLM suit la séquence."

Usage dans provider.py :
    from skills import detect_skill, inject_skill
    system = inject_skill(base_system_prompt, user_message)
"""

from __future__ import annotations

# ============================================================================
# DÉFINITION DES SKILLS
# Chaque skill a :
#   - triggers  : mots-clés qui déclenchent ce skill
#   - name      : nom lisible pour les logs
#   - prompt    : séquence de raisonnement injectée dans le contexte
# ============================================================================

SKILLS: dict[str, dict] = {

    # ── Skill 1 : Espèces autour d'une position GPS ───────────────────────────
    "local_expert": {
        "name": "LOCAL_EXPERT",
        "triggers": [
            "autour", "près", "proche", "coordonnée", "gps", "lat", "lon",
            "position", "ma position", "ici", "ville", "localisation",
            "espèces ici", "espèces autour", "où je suis",
        ],
        "prompt": """\
Pour répondre : appelle get_survey_by_gps(lat, lon, top_k=3) puis explain_survey_ecology sur le plus proche.
Si lat/lon manquent, demande-les brièvement (ex: "Tes coordonnées GPS ?").
Réponse : distance, région, F1 du site, modalité dominante, espèces (IDs numériques). Sois concis.
""",
    },

    # ── Skill 2 : Analyse régionale ou par pays ───────────────────────────────
    "regional_analyst": {
        "name": "REGIONAL_ANALYST",
        "triggers": [
            "région", "régional", "alpine", "alpin", "méditerranée", "méditerranéen",
            "continental", "atlantique", "boréal", "pannonien", "steppique",
            "france", "germany", "allemagne", "espagne", "italie", "portugal",
            "pays", "difficile", "zone", "compare", "comparaison",
        ],
        "prompt": """\
Pour répondre : vérifie d'abord via list_available_filters() que la région/pays existe, puis appelle get_statistics et get_modal_importance.
Conclus avec une interprétation écologique naturelle (pourquoi cette région est facile ou difficile ?). 2-4 paragraphes max.
""",
    },

    # ── Skill 3 : Vue d'ensemble des performances globales ───────────────────
    "performance_overview": {
        "name": "PERFORMANCE_OVERVIEW",
        "triggers": [
            "performance", "global", "général", "f1 moyen", "statistique",
            "résultat", "score", "modèle", "bilan", "vue d'ensemble",
            "comment se comporte", "ensemble du dataset",
        ],
        "prompt": """\
Appelle get_statistics() et get_modal_importance() pour avoir les chiffres réels, puis donne une synthèse courte et claire.
""",
    },

    # ── Skill 4 : Explication détaillée d'un survey par ID ───────────────────
    "survey_detail": {
        "name": "SURVEY_DETAIL",
        "triggers": [
            "survey", "site", "explication", "expliquer", "pourquoi ce site",
            "survey id", "surveyid", "ce survey", "ce site", "identifier",
        ],
        "prompt": """\
Appelle explain_survey_ecology(survey_id). Si l'ID manque, demande-le en une phrase.
Réponds de façon naturelle : localisation, pourquoi le modèle réussit ou échoue, ce que ça signifie écologiquement.
""",
    },

    # ── Skill 5 : Analyse de l'incertitude et du désaccord entre modalités ───
    "uncertainty": {
        "name": "UNCERTAINTY_ANALYSIS",
        "triggers": [
            "incertain", "désaccord", "peu fiable", "fiabilité", "confiance",
            "incohérent", "modalités en désaccord", "où se trompe",
        ],
        "prompt": """\
Appelle get_disagreement(top_k=10) pour trouver les sites incertains. Interprète pourquoi les modalités divergent (ex: Sentinel bruité, Landsat fort). Réponse concise.
""",
    },
}


# ============================================================================
# DÉTECTION D'INTENTION
# ============================================================================

_GREETINGS = {
    "hello", "bonjour", "salut", "hi", "hey", "merci", "ok", "super",
    "cool", "bien", "ciao", "bonsoir", "ça va", "ca va", "yes", "non",
}

def detect_skill(user_message: str) -> str | None:
    """
    Détecte le skill le plus pertinent pour ce message utilisateur.
    Retourne la clé du skill ou None si aucun trigger ne correspond.

    Garde-fous contre les faux positifs :
    1. Message trop court (< 4 mots) → jamais un skill
    2. Salutation pure → jamais un skill
    3. Score minimum de 2 triggers pour déclencher (évite les coïncidences)
    """
    msg = user_message.lower().strip()

    # Garde-fou 1 : message trop court
    if len(msg.split()) < 4:
        return None

    # Garde-fou 2 : salutation pure
    words = set(msg.split())
    if words.issubset(_GREETINGS):
        return None

    scores: dict[str, int] = {}

    for skill_key, skill in SKILLS.items():
        score = sum(1 for t in skill["triggers"] if t in msg)
        if score >= 2:   # ← seuil relevé : au moins 2 triggers
            scores[skill_key] = score

    if not scores:
        return None

    return max(scores, key=scores.get)


def inject_skill(base_system_prompt: str, user_message: str) -> tuple[str, str | None]:
    """
    Injecte le skill détecté dans le system prompt.

    Returns
    -------
    (enriched_system_prompt, skill_name_or_None)
    """
    skill_key = detect_skill(user_message)
    if skill_key is None:
        return base_system_prompt, None

    skill        = SKILLS[skill_key]
    skill_block  = f"\n\n{'=' * 50}\n{skill['prompt'].strip()}\n{'=' * 50}"
    enriched     = base_system_prompt + skill_block

    return enriched, skill["name"]


# ============================================================================
# TEST RAPIDE
# ============================================================================
if __name__ == "__main__":
    tests = [
        "Quelles espèces y a-t-il autour de moi ? lat=43.6, lon=3.8",
        "Donne-moi les performances en zone ALPINE",
        "Quel est le F1 moyen global du modèle ?",
        "Explique le survey 12345",
        "Quels sites sont les plus incertains ?",
        "Bonjour, comment ça va ?",           # → aucun skill
    ]
    for msg in tests:
        skill = detect_skill(msg)
        label = SKILLS[skill]["name"] if skill else "AUCUN"
        print(f"  [{label:25s}] {msg}")

# SKILL : REGIONAL_ANALYST
## Objectif
Analyser les performances du modèle sur une région biogéographique ou un pays, et expliquer pourquoi cette zone est facile ou difficile pour le modèle.

## Quand charger ce skill
Quand l'utilisateur mentionne une région (ALPINE, MEDITERRANEAN, ATLANTIC, CONTINENTAL, BOREAL, PANNONIAN, STEPPIC), un pays, ou demande une comparaison géographique.

## Séquence de raisonnement
1. Appeler `list_available_filters()` pour vérifier que la région/pays demandé existe exactement dans les données
   - Si absent → dire clairement que ce nom n'est pas dans les données et proposer les noms exacts disponibles
   - NE PAS inventer de statistiques si la région n'existe pas
2. Appeler `get_statistics(region=... ou country=...)`
3. Appeler `get_modal_importance(region=... ou country=...)`
4. Optionnel si l'utilisateur veut les cas difficiles : `get_difficult_surveys(region=..., top_k=5)`
5. Synthèse écologique : pourquoi cette région est facile/difficile ? Quel rôle jouent la végétation, le climat, la richesse spécifique ? La modalité dominante est-elle cohérente avec l'écologie de la zone ?

## Contexte écologique par région
- ALPINE : prairies d'altitude, conifères, fort gradient altitudinal → Landsat capte bien la phénologie saisonnière marquée
- MEDITERRANEAN : garrigues, sécheresse estivale, espèces rares endémiques → difficile car forte diversité spécifique locale
- ATLANTIC : influence océanique, landes, forêts feuillues → tabulaire (sol/pluie) souvent dominant
- CONTINENTAL : steppes, forêts mixtes, gradient thermique → données tabulaires très informatives
- BOREAL : forêts de conifères, phénologie courte → Landsat sur 21 ans très utile

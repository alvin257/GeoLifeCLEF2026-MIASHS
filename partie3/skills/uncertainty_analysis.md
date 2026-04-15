# SKILL : UNCERTAINTY_ANALYSIS
## Objectif
Identifier les sites où les modalités du modèle sont en désaccord, ce qui indique des prédictions peu fiables.

## Quand charger ce skill
Quand l'utilisateur demande les sites incertains, les désaccords entre modalités, ou la fiabilité des prédictions.

## Séquence de raisonnement
1. Appeler `get_disagreement(top_k=10)` → sites avec le plus fort écart entre tab/landsat/sentinel
2. Optionnel : appeler `get_difficult_surveys(top_k=5)` pour comparer avec les sites à F1 bas
3. Analyser :
   - Y a-t-il corrélation entre fort désaccord et F1 bas ?
   - Ces sites se concentrent-ils dans certaines régions ?
4. Interpréter : pourquoi les modalités divergent-elles ?
   - Ex : Sentinel brouillé par nuages → signal faible, tabulaire fort → désaccord
   - Ex : site de transition biogéographique → chaque modalité "voit" un biome différent

## Format
Réponse concise avec les top sites, puis explication écologique du désaccord.

# SKILL : PERFORMANCE_OVERVIEW
## Objectif
Donner une vue d'ensemble concise et informative des performances du modèle ModelV12 sur les 20 259 surveys du val set.

## Quand charger ce skill
Quand l'utilisateur demande les performances globales, le F1 moyen, un bilan général, ou "comment se comporte le modèle".

## Séquence de raisonnement
1. Appeler `get_statistics()` sans filtre → stats globales sur les 20 259 surveys
2. Appeler `get_modal_importance()` sans filtre → importance moyenne des 3 modalités
3. Répondre dans cet ordre :
   a. F1 moyen et médiane (contexte : baseline Kaggle ~0.15, ce modèle ~0.32)
   b. Modalité dominante globalement + interprétation écologique
   c. Top 3 régions les mieux prédites vs les moins bien prédites
   d. Top espèces les plus souvent ratées (top_missed_species)

## Format de réponse
- Réponse concise : 3-4 paragraphes
- Mettre en gras les chiffres clés
- Terminer par une interprétation écologique du résultat global

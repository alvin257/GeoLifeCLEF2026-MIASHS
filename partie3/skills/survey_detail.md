# SKILL : SURVEY_DETAIL
## Objectif
Expliquer en détail pourquoi le modèle réussit ou échoue sur un site géographique précis, avec une interprétation écologique complète.

## Quand charger ce skill
Quand l'utilisateur fournit un survey_id ou demande l'explication d'un site spécifique.

## Séquence de raisonnement
1. Vérifier qu'un survey_id (entier) est fourni. Si non → demander : "Quel est l'ID du survey ?"
2. Appeler `explain_survey_ecology(survey_id)`
   - Si erreur "non trouvé" → expliquer que ce survey n'est pas dans le val set (20 259 surveys disponibles)
3. Présenter la réponse :
   - Localisation : coordonnées, région biogéographique, contexte écologique de la région
   - Performance : F1 score, tier (bon ≥0.5 / moyen ≥0.2 / difficile <0.2), n_correct/n_true espèces
   - Modalité dominante : score + interprétation écologique (que révèle cette modalité sur ce site ?)
   - Hypothèses sur l'échec ou la réussite du modèle
   - Espèces prédites (top 5 species_ids — préciser que ce sont des identifiants numériques)

## Rappel interprétation modalités
- Tabulaire dominant → site avec caractéristiques abiotiques très distinctives (altitude, sol, climat)
- Landsat dominant → phénologie végétale marquée, perturbations passées importantes
- Sentinel dominant → texture fine du couvert végétal récent est déterminante

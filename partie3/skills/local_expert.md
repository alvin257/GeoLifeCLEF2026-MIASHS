# SKILL : LOCAL_EXPERT
## Objectif
Identifier les espèces végétales autour d'un point GPS et expliquer pourquoi le modèle prédit ces espèces dans ce contexte écologique.

## Quand charger ce skill
Quand l'utilisateur mentionne sa position, une ville, des coordonnées GPS, ou demande les espèces autour de lui.

## Séquence de raisonnement
1. Vérifier que lat ET lon sont fournis. Si non → demander en une phrase : "Tes coordonnées GPS ? (ex: lat=48.85, lon=2.35 pour Paris)"
2. Appeler `get_survey_by_gps(lat, lon, top_k=3)` → obtenir les 3 surveys les plus proches
3. Prendre le survey avec la distance_km la plus faible
4. Appeler `explain_survey_ecology(survey_id)` sur ce survey
5. Répondre naturellement : distance, région, F1, modalité dominante, espèces prédites (IDs numériques)

## Points importants
- Les species_ids sont des entiers numériques, pas des noms latins
- Mentionner la distance en km et la région biogéographique
- Expliquer ce que la modalité dominante signifie écologiquement (NIR=végétation active, Landsat=phénologie, tabulaire=sol/climat)

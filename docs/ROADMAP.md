# Feuille de route R&D : un coach de gestes robuste, fiable et original

Objectif : passer de « comparer à UN expert » à un modèle qui **sait ce qu'est un geste maîtrisé**,
mesure la qualité de façon **prouvée**, explique **quoi corriger**, et dit **« je ne sais pas »**
quand la vidéo est mauvaise. Terrain d'essai : la langue des signes (ASL). L'architecture reste
générique (kiné, gestes métiers…) : tout passe par des séquences de points `(T, 21, 3)`.

## Principe de travail
On construit **d'abord le juge, ensuite les modèles**. Chaque nouveau modèle est comparé aux
précédents sur le même banc d'essai. Un modèle n'est « meilleur » que s'il gagne sur le banc.

## Phases

| Phase | Contenu | Où ça tourne | État |
|---|---|---|---|
| 1 | **Banc de dégradations contrôlées** + interface commune des scoreurs + bases DTW | CPU | ✅ code, ⏳ résultats sur vraies données |
| 1b | **Scoreur v2 « zone normale »** : angles d'articulation, prototype DBA + bande normale, forme / rythme / complétude / amplitude, conseils expliqués | CPU | ✅ code, ⏳ résultats sur vraies données |
| 2 | Données à grande échelle : 20 signes (1 124 gestes), banc multi-signes, v2.1 (faute locale, orientation) | CPU, machine de Lolo | ✅ banc v2 et v2.1 ; ⏳ complétude, petites fautes |
| 2b | **Emplacement et mouvement** : position du poignet par rapport aux épaules (pose MediaPipe), ajoutée au modèle ; banc corrigé (fautes orientées « loin de la norme ») | CPU, machine de Lolo | ✅ intégré ; complétude améliorée mais insuffisante → phase 3 |
| 3 | **Encodeur de gestes** : Transformer spatio-temporel sur le graphe de la main, pré-entraîné en auto-supervisé (masquage de points / d'instants) | CPU (pas de GPU chez Lolo) | ✅ entraîné (60 signes, 21 371 gestes) ; ≈ v2, mieux sur l'orientation |
| 4 | **« Manifold expert »** par signe : zone normale des signeurs, score = position dans cette zone | CPU | à faire |
| 5 | **Feedback explicable** : soft-DTW vers un prototype appris + attribution par articulation et par instant | CPU/GPU | à faire |
| 6 | **Fiabilité** : ensemble de modèles + prédiction conforme → le coach peut s'abstenir | CPU | ✅ garantie vérifiée (1 % de fausses fautes) ; détection à améliorer |
| 6b | **Précision des doigts** (v3) : courbure par doigt, chaque écart jugé à sa propre échelle | CPU | ✅ index/majeur/pouce mieux vus, garantie conservée (3 %) ; limite = variabilité des natifs |
| 7 | **Reconnaissance automatique du signe** : réseau SignNet, jugement direct | CPU | ✅ 86 % bon signe, 93 % dans le top 3 (21 signes), jugement direct sans choix ; 83 % à 80 signes (94 % top 3) avec visage + mouvement ; 83 % sur vraies vidéos webcam (ASL Citizen) ; adaptation aux vidéos de l'utilisateur |

## Le banc d'essai (phase 1), en une phrase
On abîme volontairement de bons gestes d'une quantité connue (doigt plié de 30°, main tournée,
tremblement, geste trop petit, hésitation, geste inachevé…) et on vérifie que le score baisse
**dans l'ordre et proportionnellement**, tout en restant **stable** face à ce qui n'est pas une faute
(vitesse globale, taille de la main, caméra penchée, images perdues, bruit du capteur).
Détails : [BENCHMARK.md](BENCHMARK.md).

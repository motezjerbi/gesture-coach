# Gesture Coach : expert vs débutant

Compare des gestes de la main (signe ASL bye) à un geste de référence, avec MediaPipe + DTW.

## Pipeline
vidéo → points MediaPipe → normalisation → alignement DTW avec l'expert → score + conseils

## Architecture
- src/preprocessing.py : normalisation des séquences
- src/compare.py : DTW entre deux séquences
- scripts/inspect_one.py : dessine une main
- scripts/build_processed.py : parquet → data/processed/bye.npz
- scripts/find_expert.py : matrice DTW et choix de l'expert
- src/feedback.py : score /100 et conseils par doigt et par phase
- scripts/coach.py : calibre le score et coache une ou plusieurs personnes
- src/viz.py : image expert (bleu) vs élève (rouge) à 3 instants + courbe d erreur par doigt

## Avancement
- [x] 1-4 Environnement, Kaggle, données, inspection
- [x] 5 Prétraitement
- [x] 6-7 DTW + choix de l'expert
- [x] 8 Score et feedback par doigt
- [x] 9 Visualisation
- [x] 10 Démo vidéo perso

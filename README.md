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
- src/degradations.py : fautes et nuisances contrôlées (doigt plié de X°, tremblement, caméra penchée…)
- src/scorers.py : interface commune des scoreurs (expert unique DTW, k voisins DTW, futurs modèles)
- src/benchmark.py + scripts/run_benchmark.py : banc de dégradations contrôlées (voir docs/BENCHMARK.md)
- src/synthetic.py : mains synthétiques pour tester sans données
- src/features.py : la main décrite par 21 angles (flexions, écartements, inclinaisons)
- src/manifold.py : scoreur v2 « zone normale » (prototype + bande normale, 4 composantes, conseils)
- scripts/download_signs.py : télécharge depuis Kaggle seulement les fichiers de quelques signes
- scripts/build_signs.py : construit data/processed/<signe>.npz pour plusieurs signes (--list, --signs, --top)
- scripts/coach_v2.py : note et conseils v2 pour une séquence du dataset ou votre vidéo
- tests/ : tests automatiques (`python -m pytest -q`)

## Vers un modèle robuste
Feuille de route R&D : [docs/ROADMAP.md](docs/ROADMAP.md). Données : [docs/DATA.md](docs/DATA.md). Banc d'essai : [docs/BENCHMARK.md](docs/BENCHMARK.md).

## Avancement
- [x] 1-4 Environnement, Kaggle, données, inspection
- [x] 5 Prétraitement
- [x] 6-7 DTW + choix de l'expert
- [x] 8 Score et feedback par doigt
- [x] 9 Visualisation
- [x] 10 Démo vidéo perso
- [x] R&D phase 1 : banc de dégradations contrôlées (code + tests, résultats synthétiques)
- [x] R&D phase 1 : résultats sur les vraies données bye (la DTW mesure surtout l'orientation)
- [x] R&D phase 1b : scoreur v2 « zone normale » (code + tests, résultats synthétiques)
- [x] R&D phase 1b : banc v2 sur les vraies données bye (5 fautes sur 8 passent à OK, caméra neutralisée)
- [ ] R&D phase 2 : plusieurs signes, dont des signes non répétitifs

## Reprendre le travail (WSL)
Depuis PowerShell :
```
wsl -d Ubuntu
cd /mnt/c/Users/user/gesture-coach
source ~/gc-venv/bin/activate
git pull origin claude/project-thread-qdpawd
```
Données : `data/raw` (train.csv + parquets), archive Kaggle complète dans `/mnt/c/Users/user/kaggle_asl`.

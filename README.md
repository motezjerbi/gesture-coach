# Gesture Coach : expert vs débutant

Compare des gestes de la main (signe ASL bye) à un geste de référence, avec MediaPipe + DTW.

## Montrer le projet
`python scripts/creer_demo.py` crée une page autonome à ouvrir ou à envoyer : [docs/DEMO.md](docs/DEMO.md).

## Lancer l'application (le plus simple)
```
streamlit run accueil.py
```
puis ouvrir http://localhost:8501 dans le navigateur. Guide pas à pas : [docs/INTERFACE.md](docs/INTERFACE.md).

Pour que le coach reconnaisse seul le signe de votre vidéo, entraînez une fois la reconnaissance (~2 min pour 21 signes, ~30 min pour 80) :
```
python scripts/train_recognizer.py
```
Détails : [docs/RECOGNITION.md](docs/RECOGNITION.md).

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
- src/manifold.py : scoreur v2 « zone normale » (prototype + bande normale, 5 composantes, conseils) et v3 « précision des doigts » (chaque doigt jugé à sa propre échelle, utilisé par coach_v2.py)
- scripts/download_signs.py : télécharge depuis Kaggle seulement les fichiers de quelques signes
- scripts/build_signs.py : construit data/processed/<signe>.npz pour plusieurs signes (--list, --signs, --top)
- src/encoder.py : encodeur de gestes appris (phase 3) et scoreur hybride
- src/reliability.py : verdict à fausse alarme garantie (prédiction conforme) et abstention
- scripts/evaluate_reliability.py : mesure de la fiabilité sur plusieurs signes
- scripts/train_encoder.py : pré-entraînement de l'encodeur (CPU)
- scripts/coach_v2.py : note et conseils v2 pour une séquence du dataset ou votre vidéo
- app.py + src/app_logic.py : interface dans le navigateur (Streamlit)
- src/video.py : vidéo → points MediaPipe (main + épaules)
- src/recognizer.py + scripts/train_recognizer.py : reconnaissance automatique du signe (réseau SignNet)
- scripts/adapt_recognizer.py : adapte la reconnaissance à vos vidéos confirmées (data/perso)
- scripts/diagnose_recognition.py : pourquoi une vidéo est mal reconnue
- scripts/asl_citizen.py : vraies vidéos webcam (ASL Citizen) pour mesurer et entraîner la reconnaissance
- src/actions.py, src/action_video.py, pages/ : actions du quotidien (manger, boire, téléphoner…), voir docs/ACTIONS.md
- scripts/reconnaitre_actions.py : actions dans une vidéo ; scripts/train_actions.py et train_camera.py : apprentissage et mesure (de près, caméras fixes)
- tests/ : tests automatiques (`python -m pytest -q`)

## Vers un modèle robuste
Feuille de route R&D : [docs/ROADMAP.md](docs/ROADMAP.md). Données : [docs/DATA.md](docs/DATA.md). Encodeur : [docs/ENCODER.md](docs/ENCODER.md). Fiabilité : [docs/RELIABILITY.md](docs/RELIABILITY.md). Doigts : [docs/FINGERS.md](docs/FINGERS.md). Reconnaissance : [docs/RECOGNITION.md](docs/RECOGNITION.md). Banc d'essai : [docs/BENCHMARK.md](docs/BENCHMARK.md).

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
- [x] R&D phase 2 : 20 signes réels, emplacement du poignet
- [x] R&D phase 3 : encodeur appris + ensemble
- [x] R&D phase 4 : coach fiable (verdict garanti, abstention, découpage)
- [x] Précision des doigts : scoreur v3 (index/majeur/pouce mieux vus, garantie conservée)
- [x] Interface de test dans le navigateur (natifs abîmés + votre vidéo)
- [x] Actions du quotidien : premier prototype, plusieurs personnes par vidéo
- [ ] Démo finale sur votre propre vidéo

## Reprendre le travail (WSL)
Depuis PowerShell :
```
wsl -d Ubuntu
cd /mnt/c/Users/user/gesture-coach
source ~/gc-venv/bin/activate
git pull origin claude/project-thread-qdpawd
```
Données : `data/raw` (train.csv + parquets), archive Kaggle complète dans `/mnt/c/Users/user/kaggle_asl`.

## Phase 3 : entraîner l'encodeur sur l'archive complète (CPU)
```
pip install torch --index-url https://download.pytorch.org/whl/cpu
python scripts/download_signs.py --top 100 --per-sign 400 --zip /mnt/c/Users/user/kaggle_asl/asl-100-google-slr.zip
python scripts/build_signs.py --top 100 --max-per-sign 400
python scripts/train_encoder.py --all --exclude <les 20 signes du banc> --emplacement --epochs 15
python scripts/run_benchmark.py --signs <les 20 signes du banc> --scorers v2,enc --emplacement
```

# Données

Source : dataset Kaggle `najaf456ali/asl-100-google-slr` (format Google ASL Signs : un fichier
parquet par vidéo, colonnes `frame, type, landmark_index, x, y, z`). Index : `data/raw/train.csv`
(`path, participant_id, sequence_id, sign`), 31 724 vidéos.

## Acquisition
1. Archive complète téléchargée une fois (13 Go) :
   `kaggle datasets download najaf456ali/asl-100-google-slr -p /mnt/c/Users/user/kaggle_asl`
2. Extraction des seuls fichiers utiles :
   `python scripts/download_signs.py --top 20 --per-sign 60 --zip <archive>`
3. Prétraitement (main dominante, poignet à l'origine, taille 1, miroir des mains gauches) :
   `python scripts/build_signs.py --top 20` → `data/processed/<signe>.npz` (main) et
   `<signe>_loc.npz` (emplacement du poignet par rapport aux épaules, en largeurs d'épaules)

Le téléchargement fichier par fichier via l'API Kaggle est déconseillé : il a été refusé puis
bloqué (erreur 429).

## Jeu de travail phase 2 (20 signes, 60 vidéos max par signe)

| signe | séquences | ignorées (< 5 images) | durée médiane | personnes |
|---|---|---|---|---|
| bye | 61 | 4 | 20 | 21 |
| bird | 56 | 4 | 24 | 20 |
| duck | 56 | 4 | 22 | 20 |
| lips | 58 | 2 | 23 | 20 |
| wake | 56 | 4 | 19 | 20 |
| look | 54 | 6 | 16 | 20 |
| shhh | 57 | 3 | 20 | 21 |
| uncle | 52 | 8 | 20 | 18 |
| who | 57 | 3 | 22 | 20 |
| brown | 58 | 2 | 18 | 21 |
| nuts | 59 | 1 | 17 | 20 |
| sleepy | 49 | 11 | 22 | 19 |
| donkey | 53 | 7 | 20 | 20 |
| pretend | 58 | 2 | 16 | 18 |
| fireman | 56 | 4 | 20 | 20 |
| listen | 54 | 6 | 18 | 20 |
| hear | 57 | 3 | 16 | 20 |
| mouse | 57 | 3 | 24 | 20 |
| cow | 56 | 4 | 19 | 20 |
| toothbrush | 50 | 10 | 24 | 19 |

**Total : 1 124 séquences, environ 20 personnes par signe.** Les gestes sont courts (16 à 24 images
en médiane). 3 à 18 % des vidéos par signe sont trop courtes (détection ratée) : c'est ce que le
garde-fou `can_judge()` doit filtrer au moment du coaching.

Remarque : `bye.npz` contient maintenant 61 séquences (contre 40 en phase 1) ; les résultats de
phase 1 restent ceux documentés dans `BENCHMARK.md`.

## Jeu complet (phase 3)
L'archive contient 80 signes (31 724 vidéos), extraits en entier puis préparés avec
`build_signs.py --top 100 --max-per-sign 400`. 60 signes servent au pré-entraînement de l'encodeur,
les 20 signes du banc ne sont jamais vus à l'entraînement.

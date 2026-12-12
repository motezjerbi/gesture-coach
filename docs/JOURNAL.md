# Journal du projet

## Étapes 1-4 : environnement et données
- WSL Ubuntu + venv, clé Kaggle, dataset asl-100-google-slr, signe bye : 42 fichiers.

## Étape 5 : prétraitement
- 40 séquences gardées, de 5 à 192 frames.

## Étapes 6-7 : DTW + expert
- Expert : 49445_1023585966 (0,094). Plus éloigné : 28656_1236740204 (0,279).

## Étape 8 : score et feedback
- Le geste est aligné sur l'expert (DTW), puis on mesure l'erreur par doigt et par phase (début, milieu, fin).
- Sens de l'erreur : distance bout du doigt / poignet plus grande que chez l'expert = trop tendu, sinon trop plié.
- Score calibré sur les distances à l'expert : 10e percentile = 100/100 (0,061), 90e percentile = 0/100 (0,125).
- Exemples : 4718_1124952146 = 0/100 (doigts trop tendus en début de geste) ; 30680_1329657369 = 100/100.
- Utilisation : python scripts/coach.py [id_sequence ...]

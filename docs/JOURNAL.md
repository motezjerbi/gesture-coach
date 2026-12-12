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

## Étape 9 : visualisation
- coach.py génère outputs/compare_<id>.png : mains superposées au début, au milieu et à la fin, plus une courbe d'erreur par doigt.
- 4718_1124952146 (0/100) : erreur forte tout le long sauf sur le pouce.
- 30680_1329657369 (100/100) : erreur faible, sauf un pic au début.
- Limite observée : les mains sont parfois tournées l'une par rapport à l'autre, car l'orientation n'est pas normalisée. Prochaine étape : alignement de rotation.

## Étape 9b : alignement de rotation
- À chaque instant, la main de l'élève est tournée pour que l'axe poignet → base du majeur coïncide avec celui de l'expert (rotate_to dans feedback.py).
- L'erreur par doigt ne mesure plus que la forme des doigts ; l'écart d'orientation est mesuré à part (conseil si > 20°).
- Résultat : la paume se superpose au milieu du geste. Les écarts restants viennent du pliage des doigts (l'expert plie les doigts pour « bye », l'élève 4718 garde la main tendue).

## Étape 10 : coach sur sa propre vidéo
- scripts/video_to_landmarks.py : vidéo → MediaPipe Hand Landmarker → parquet au format Kaggle.
- scripts/coach_me.py : score, conseils et image outputs/me_<nom>.png.
- WSL : il a fallu installer libgles2 (sudo apt install libgles2).
- Premier test (bye.mp4) : 107 frames sur 109 détectées, distance 0,124 ; écarts surtout au début (main qui entre dans le champ) et main tournée de 23° au milieu.
- Échelle du score élargie : 0/100 = pire signeur Kaggle (au lieu du 90e percentile).

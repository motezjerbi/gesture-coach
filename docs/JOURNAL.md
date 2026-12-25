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

## R&D phase 1 : banc de dégradations contrôlées
- Nouveau cap : un modèle robuste, fiable et original plutôt qu'un livrable rapide. Feuille de route : docs/ROADMAP.md.
- Principe : construire le juge avant les modèles. On abîme de bons gestes d'une quantité connue (13 dégradations : 8 fautes, 5 nuisances) et on vérifie que le score suit.
- Tous les scoreurs partagent la même interface (fit, badness, score), pour comparer l'actuel DTW aux futurs modèles appris.
- DTW réécrit en version vectorisée (mêmes résultats, testé).
- Résultats sur 30 gestes synthétiques : DTW ne voit pas les hésitations (le score s'améliore !) ni les gestes inachevés, et une caméra penchée de 30° fait perdre ~97 points. Plusieurs références (5 voisins) détectent mieux les doigts mal pliés que l'expert unique. Détails : docs/BENCHMARK.md.
- À faire : lancer le banc sur les vraies données bye (python scripts/run_benchmark.py).

## R&D phase 1 : résultats sur les vraies données bye
- Banc lancé par Lolo sur 40 gestes bye. Seule la rotation de la main est bien détectée. Doigt plié de 60° : effet ≈ 0,1 σ (invisible). Geste trop petit, hésitation, inachevé : le score ne baisse pas, parfois il monte. Caméra penchée de 30° : jusqu'à −44 points.
- Conclusion : le score DTW actuel mesure surtout l'orientation de la main. Plan du scoreur v2 : angles d'articulation, normalisation par la variabilité des références, mesures de rythme, complétude et amplitude (détails dans docs/BENCHMARK.md).
- Note : installer pytest dans le venv (pip install -r requirements.txt).

## R&D phase 1b : scoreur v2 « zone normale »
- La main est décrite par 21 angles au lieu de 63 coordonnées. Piège rencontré : un angle « non signé » mélange flexion et écartement ; on mesure donc la flexion autour de l'axe latéral de chaque articulation, et l'écartement dans le plan de la paume. Les tests vérifient qu'un doigt plié de 30° donne exactement +30° sur ce doigt et rien ailleurs.
- Prototype = moyenne alignée de toutes les références (DBA), plus une bande normale (moyenne et écart-type par instant et par angle). Plus d'expert unique.
- 4 composantes : forme, rythme (hésitation), complétude (DTW à fin libre), amplitude. Chaque référence est jugée par une bande construite sans elle (leave-one-out).
- Synthétique : les 8 fautes sont détectées et la caméra penchée n'a plus aucun effet. Reste fragile au bruit capteur.
- Nouveau : python scripts/coach_v2.py <id ou parquet> donne la note, les 4 écarts et des conseils (« majeur : flexion base trop plié en début de geste »).

## R&D phase 1b : v2 sur les vraies données bye
- 5 fautes sur 8 passent à OK (flexions des 3 doigts, tremblement, hésitation) ; caméra penchée : 0 point perdu (contre −44 avant).
- Échec restant : geste inachevé, mais « bye » est répétitif (moins d'allers-retours ≠ faute nette). À mesurer sur des signes non répétitifs.
- 4718_1124952146 n'a que 5 images : ce n'était pas un débutant mais une détection ratée. Ajout d'un garde-fou : le coach refuse de noter une séquence trop courte.

## R&D phase 2 (début) : plusieurs signes
- scripts/build_signs.py : lit data/raw/train.csv (path, participant_id, sequence_id, sign), garde les fichiers présents, construit un .npz par signe (200 séquences max par signe).
- run_benchmark.py accepte --signs a,b,c et produit outputs/benchmark_moyenne.md : moyenne de chaque mesure sur les signes, et nombre de signes où le verdict est OK. Au-delà de 60 références, tirage au hasard (pour la vitesse).
- Constat : seuls les 42 fichiers de « bye » étaient téléchargés. scripts/download_signs.py télécharge depuis Kaggle uniquement N fichiers par signe (60 par défaut), en sautant ceux déjà présents. build_signs.py retrouve désormais les fichiers par leur nom, où qu'ils soient sous data/raw.
- Téléchargement fichier par fichier refusé par Kaggle (1 163 échecs, puis blocage 429 temporaire). Correctif : download_signs.py envoie une requête à la fois, fait une pause et s'arrête au premier refus.
- Solution retenue : archive complète téléchargée en une requête (13 Go, /mnt/c/Users/user/kaggle_asl), puis extraction des 20 signes visés seulement (option --zip, sans réseau).
- 20 signes prêts : 1 124 séquences, ~20 personnes par signe, durée médiane 16 à 24 images. Détail dans docs/DATA.md.

## R&D phase 2 : banc sur 20 signes
- v2 vs expert unique : la v2 voit les fautes que l'ancien score ne voit jamais (flexions, tremblement, geste trop petit, hésitation : 0/20 avant ; hésitation 20/20 avec la v2) et ignore la caméra penchée (20/20 contre 1/20).
- Limites : effets souvent < 1 σ (fautes de doigt diluées dans la moyenne des 21 angles), orientation mal vue (1/20), geste inachevé jamais détecté (0/20).
- v2.1 : composante « faute locale » (pire angle) et orientation complète vue depuis la main (ajout de « rotation latérale »), toujours insensible à la caméra penchée. Détails : docs/BENCHMARK.md.
- Banc v2.1 sur 20 signes : rotation de la main 1 → 11 signes OK, flexion du pouce 11 → 13, bruit capteur 15 → 18 ; effets des fautes de doigt ×1,3 à ×1,7. Inachevé toujours 0/20.

## R&D phase 2b : diagnostic sur les vraies données
- Données des 20 signes reçues ; banc v2.1 reproduit à l'identique côté Claude (on peut désormais itérer sans relancer sur la machine de Lolo).
- Geste inachevé : la forme de la main bouge très peu pendant ces signes (0,03 à 0,13 σ par image). Le déroulé du geste est surtout dans l'emplacement et le trajet de la main, que le prétraitement jetait (poignet à l'origine). Ajout de load_hand_and_location() : poignet par rapport au milieu des épaules, en largeurs d'épaules ; build_signs.py écrit aussi <signe>_loc.npz. Tests sur parquets factices.
- Petites fautes : non-monotonie en partie normale (un geste un peu sous la moyenne s'en rapproche d'abord). Le banc sera corrigé.
- Essai écarté : prototype à la durée médiane (résultat mitigé).
- Données v2 reçues (emplacement connu à 100 %). Emplacement intégré au modèle comme 22e point (x, y du poignet / épaules) : les dégradations de forme de la main ne le touchent pas, les dégradations temporelles si.
- Bug trouvé : prototypes de 186 à 196 images pour des gestes de ~20 (médoïde mal choisi). Corrigé : références aberrantes écartées, médoïde parmi les durées normales.
- Complétude recalibrée : corrélation avec la part coupée 0,27 → 0,49, mais toujours 0/20 au verdict. Les fautes de doigt reculent (index 8 → 3-4 signes). Essai « max » au lieu de « somme » pour combiner les notes : moins bon, écarté.
- Bilan : les réglages manuels plafonnent ; tableau comparatif A/B/C dans docs/BENCHMARK.md. Prochaine étape proposée : encodeur appris (phase 3).

## R&D phase 3 : encodeur de gestes appris
- Pas de carte graphique NVIDIA chez Lolo : modèle volontairement petit (~100 000 paramètres), entraînable sur CPU.
- src/encoder.py : Transformer temporel sur les angles + emplacement ; pré-entraînement sans étiquettes (reconstruction masquée + invariance aux nuisances). Les fautes du banc ne sont jamais vues à l'entraînement.
- Scoreur hybride : forme dans l'espace appris, rythme/complétude/amplitude sur les angles (sinon l'hésitation devient invisible : 9/10 → 0/10).
- Premier essai sur 10 signes (560 gestes), testé sur 10 autres : moins bon que la v2 sur la forme, attendu avec si peu de données. Entraînement complet (~25 000 gestes) à lancer chez Lolo. Détails : docs/ENCODER.md.
- Entraînement complet chez Lolo : archive = 80 signes ; pré-entraînement sur 60 signes hors banc (21 371 gestes, 15 époques, 62 min CPU). Sur les 20 signes jamais vus : encodeur ≈ v2 ; mieux sur l'orientation (14 vs 11), moins bien sur index/majeur (2 vs 4, 1 vs 5) ; inachevé 0/20 pour les deux. Prochaine étape : ensemble v2 + encodeur et intervalles de confiance du banc.

## R&D phase 3b : banc fiabilisé + ensemble
- Banc : 10 gestes de test par signe, intervalles de confiance à 90 % (bootstrap sur les signes).
- Encodeur reçu de Lolo ; chargement sécurisé (weights_only : le fichier ne peut pas exécuter de code).
- Ensemble v2 + encodeur : meilleur total (fautes 66/160, nuisances 89/100) contre v2 64/86 et encodeur 64/81. Gain net démontré : orientation (9 → 14). Recul : geste trop petit (9 → 4). Détails : docs/ENCODER.md.

## R&D phase 4 : fiabilité
- Verdict conforme : faute si p ≤ 5 %, incertain si p ≤ 20 %, sinon conforme ; abstention si vidéo trop courte/longue ou trop bruitée (indice de zigzags des angles, règle conforme).
- Sur 20 signes, 214 natifs mis de côté : 1 % de fausses fautes (garantie ≤ 5 %), nuisances 0-2 %, vidéos très bruitées refusées à 84-98 %. Détection à sévérité moyenne : hésitation 91 % signalée, pouce 59 %, autres 17-46 %. 22 % d'abstentions sur natifs (durée). Détails : docs/RELIABILITY.md.
- can_judge : minimum abaissé de 10 à 6 images (12 % des vidéos réelles ont moins de 10 images).

## Découpage de la partie active
- Hypothèse (images immobiles avant/après le signe) vérifiée et réfutée : les vidéos Kaggle sont déjà cadrées. Vraie cause des refus : 11 % de vidéos très longues (signe répété ou lent).
- Découpage par alignement : au-delà de 2× la durée médiane, le coach garde la fenêtre la plus proche du geste type. Natifs refusés : 22 % → 8 %, fausses fautes toujours 1 %. Effet secondaire : une hésitation hors de la fenêtre n'est pas vue sur les vidéos longues.

## Précision des doigts (scoreur v3)
- Diagnostic : entre natifs, la courbure de l'index varie de 26° et celle du majeur de 30° (pouce : 13°). Une faute de 45° reste dans la norme pour l'index et le majeur ; la « faute locale » v2 (pire angle sur 24) la noyait dans le bruit des angles naturellement variables.
- v3 : courbure totale de chaque doigt + chaque écart jugé à sa propre échelle chez les natifs. AUC index 0,63 → 0,66, majeur 0,63 → 0,65, pouce 0,82 → 0,88 (gains significatifs, IC 90 %) ; légère baisse hésitation / geste trop petit (−0,02).
- À 90° : index signalé 62 → 77 %, majeur 60 → 71 %, pouce 91 → 99,5 %. Natifs : 3 % de fausses fautes (garantie ≤ 5 %).
- Écartés : bande robuste (pas mieux), une zone par variante du signe (pas significatif, calcul ×2). Détails : docs/FINGERS.md.

## Interface de test
- Demande de Lolo : tester sans la console. app.py (Streamlit) : choix du signe, gestes de natifs jamais vus (abîmables : faute + intensité), dépôt d'une vidéo perso ; verdict fiable, conseils, barres par doigt et par aspect, dessin de la main vs un natif proche.
- src/video.py : la vidéo perso est lue avec MediaPipe main + pose (épaules), pour que l'emplacement compte aussi ; scripts/video_to_landmarks.py l'utilise. Testé de bout en bout dans un navigateur automatisé. Guide : docs/INTERFACE.md.

## Premier test sur la vidéo de Lolo
- Vidéo « bye » de Lolo : verdict conforme (p = 0,26), mais « geste incomplet » affiché. Diagnostic : vidéo de 107 images pour un geste type de 20 ; les pauses avant/après faussaient le jugement.
- Mesuré : un bon geste ralenti avec des pauses était classé « faute » 28 % du temps. Correctif : main immobile retirée avant/après, puis recherche du geste. 28 → 5 %, natifs inchangés. Détails : docs/RELIABILITY.md.
- Interface : « À corriger » (écart > 2) séparé des petits écarts normaux, écarts en mots simples, message sur le passage jugé.

## Deuxième test sur la vidéo de Lolo
- Dessin trompeur : il montrait toute la vidéo (préparation comprise), pas les images jugées. Corrigé : images jugées, alignées dans le temps avec le natif, à la même taille. Pas de main en miroir (pouces du même côté).
- Vrai problème trouvé : format de la vidéo. Natifs Kaggle en portrait (rapport ~0,75), vidéo perso souvent en paysage : main écrasée en largeur, bons gestes classés « faute » 21 % au lieu de 3 %. Correctif dans src/video.py (x et z ramenés au format des natifs).
- Découpage : trois réglages comparés, aucun meilleur partout ; réglage actuel conservé (détails : docs/RELIABILITY.md).

## Vidéo de Lolo analysée image par image
- Pas de miroir, forme de main typique. Cause du « geste incomplet » : ~4 allers-retours en 3,6 s contre ~0,7 s chez les natifs ; le découpage gardait la fenêtre la plus courte (un demi-mouvement).
- Correctif : parmi les fenêtres presque aussi bonnes (à 20 % près), la plus longue. Vidéo de Lolo : conforme (p = 0,45), « incomplet » 0. Fausses alarmes sur longues vidéos 23 → 15 %. Détails : docs/RELIABILITY.md.

## Vidéo « drink » de Lolo
- Vraie bouteille utilisée : main non détectée pendant qu'on boit (46 images), le coach jugeait l'ouverture du bouchon. Nouveau garde-fou : pas de note si la main disparaît longtemps au milieu de la vidéo. Rappel : les signes se font à vide.
- « drink » refait à vide : MediaPipe changeait l'étiquette gauche/droite de la main devant la bouche, 38 images jetées. Corrigé (étiquette unique si une seule main est suivie).

## Juger le geste en entier
- Demande de Lolo après « drink » : ne plus juger seulement le meilleur passage. Trois variantes mesurées ; retenue : moyenne de tous les passages, calibrée sur des natifs jamais vus mis au format vidéo perso.
- Détection sur vidéos longues : hésitation 52 → 99 %, index 31 → 41 %, faute sur 1 répétition sur 3 : 11 → 21 %. Fausses fautes sur bons gestes longs 5,1 % en moyenne (5 % promis, garantie désormais empirique sur ces vidéos). « drink » de Lolo : incertain (p = 0,15). Détails : docs/RELIABILITY.md.

## Reconnaissance automatique du signe
- Demande de Lolo : ne plus choisir le signe dans une liste. Essais : zones normales des coaches (30 % de bon signe), plus proche voisin DTW (79 %), petit réseau SignNet entraîné avec des gestes mis au format vidéo perso (retenu : 85 %, 93 % dans le top 3).
- Signe inconnu refusé 42 % du temps seulement : l'interface montre donc le top 3, choisit le premier, et laisse corriger en un clic. Sous 40 % de confiance, elle demande.
- Vidéos de Lolo : drink reconnu ; bye pris pour fireman, et le coach fireman lui-même le trouve conforme (p = 0,79) : signes trop proches pour cette vidéo. Détails : docs/RECOGNITION.md.

## Reconnaissance sans aucune sélection
- Lolo, 80 signes : 77 min d'entraînement, perte 1,48, sa vidéo drink sortie kitty 22 % / cat 21 % / drink 18 %. Lolo veut aucun choix à faire.
- Entraînement 8 fois plus rapide (angles calculés une fois, variations faites sur les angles). Réseau 2 fois plus grand, 40 époques, 4 lectures de la vidéo, cat et kitty regroupés (même geste) : 86,4 % / 93,4 % top 3 sur 21 signes (avant 84,8 / 92,6).
- Vérification des candidats par leurs coaches : essayée, aucun gain, écartée.
- Interface : le signe reconnu est jugé directement ; correction repliée et facultative.

## Reconnaissance à 80 signes, réglages automatiques
- --eval chez Lolo (76 signes connus) : 78,1 % bon signe, 91,1 % top 3 ; format vidéo perso 77,3 %. Sa vidéo drink : reconnue à 53 %, sans aucune sélection.
- Seuil adapté au nombre de signes (0,3 au-delà de 30 signes : 80 % des bons signes sans avertissement, 65 % des inconnus signalés) et 80 époques (la perte baissait encore). Vérifié sans perte sur 21 signes.

## Reconnaissance : visage et mouvement
- 80 époques chez Lolo : 77,5 % (avant 78,1 %), aucun gain ; la perte reste haute même à l'entraînement : il manque de l'information.
- Ajouts : bouts du pouce et de l'index par rapport à la bouche (pose MediaPipe), direction et vitesse du poignet. Mouvement mesuré sur 21 signes, 3 tirages : +2,1 / +0,3 / 0 point. Visage à mesurer chez Lolo après `build_signs.py --refaire`.
- Chez Lolo, 80 signes : 78,1 → 83,2 % bon signe, top 3 91,1 → 94,0 %, format vidéo perso 77,3 → 83,8 %, inconnus refusés 65 → 75 %.

## Reconnaissance : montée et descente de la main
- Recul chez Lolo après le visage : sa vidéo drink sortie « food » 10 %. Diagnostic (nouvel outil scripts/diagnose_recognition.py) : la vidéo contient la montée et la descente de la main, absentes des clips de natifs ; le pouce est en moyenne loin sous la bouche.
- Correctif : le modèle apprend aussi des gestes avec trajets depuis et vers le repos (21 signes : 73,6 → 77,5 % sur ce format, rien perdu ailleurs). Recherche du meilleur passage : essayée, neutre, désactivée.
- Après réentraînement chez Lolo : drink revenu 1er (20 %, avant 19e).

## Apprendre à partir des vidéos de l'utilisateur
- Interface : confirmer le signe et garder la vidéo (points seulement, data/perso) ; bouton « Adapter la reconnaissance à mes vidéos » (scripts/adapt_recognizer.py).
- Adaptation : copie du modèle, apprentissage lent sur vidéos perso + natifs rejoués. Mesure : natifs 82,4 → 82,0 % ; bye de Lolo appris sur une moitié, testé sur l'autre : 7e → 2e. Plusieurs vidéos par signe nécessaires.
- Correctif : une vidéo enregistrée sous un signe puis sous un autre était gardée deux fois (Lolo : drink + look). Chaque vidéo a maintenant une empreinte unique ; la réenregistrer remplace l'étiquette (bouton « Corriger »).

## Vraies vidéos webcam (ASL Citizen)
- Lolo ne veut pas se filmer sans cesse. Choix : ASL Citizen (webcam, 52 signeurs, consentement, licence recherche non commerciale) plutôt que WLASL (liens YouTube souvent morts) ou des vidéos générées par IA (doigts faux).
- scripts/asl_citizen.py : extraction de nos signes directement dans le zip (reprise possible), mesure sur les signeurs test ; train_recognizer.py --citizen.
- Mesure réelle (modèle Kaggle seul) sur 1 035 vidéos webcam de signeurs jamais vus : 68,2 % bon signe, 82,3 % top 3. Écart Kaggle → webcam : 15 points.
- Réentraînement avec les signeurs ASL Citizen train/val : 68,2 → 83,1 % bon signe, 82,3 → 93,9 % top 3 sur les signeurs test jamais vus.

## Juge et vidéos webcam
- 3 vidéos drink de signeurs ASL Citizen : reconnues 3/3 (89, 34, 93 %), jugées conforme / incertain / conforme. Mesure à grande échelle préparée (scripts/evaluate_judge_citizen.py) avant de changer le juge.
- Mesure chez Lolo (1 035 vidéos) : fausses fautes 11,2 % (juge Kaggle) → 2,8 % (juge webcam), détection égale ou meilleure sauf hésitation 100 → 94 %. Juge webcam retenu pour « Ma vidéo ».
- Contrôle par aspect mesuré sur 1 035 vidéos : fausses fautes 2,8 → 1,2 % mais bons gestes signalés 22,2 → 25,0 %, détection moyenne 56,0 → 56,8 %. Non retenu (reste une option).


## Deux mains (23 décembre)

- Kaggle : l'autre main n'apparaît presque jamais (vidéos filmées au téléphone) : 65,4 → 65,7 %, rien à conclure.
- ASL Citizen, 31 signes : 77,1 → 82,5 % (signes à deux mains 76,9 → 84,7 %). Retenu.
- Extension à tous les signes : `_other.npz`, extraction `--deux-mains --tous`, `train_recognizer --deux-mains`,
  autre main cachée dans 30 % des exemples (piège Kaggle / webcam), application à deux mains si le modèle a 26 points.
- Juge sur les 119 signes webcam seuls : 2,7 % de fausses fautes, comme les autres signes.

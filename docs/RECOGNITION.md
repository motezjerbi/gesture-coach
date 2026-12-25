# Reconnaissance automatique du signe

Demande de Lolo : « je veux que l'agent détecte le geste intelligemment, pas de sélection ».
On dépose une vidéo ; le coach **reconnaît** quel signe a été fait, puis le juge **directement** avec le
coach de ce signe. Aucune liste à choisir. Une correction reste possible, repliée et facultative.

## Comment ça marche
1. La vidéo est lue (main + épaules), la préparation et les pauses sont retirées (comme pour le jugement).
2. Un réseau de neurones (`src/recognizer.py`, `SignNet`) lit la suite des 24 caractéristiques
   de la main (22 angles + emplacement du poignet par rapport aux épaules), ramenée à 32 instants.
   Trois couches de convolutions dans le temps (128, 192, 256 canaux), puis moyenne et maximum sur
   le temps, puis une probabilité par signe appris. La vidéo est lue 4 fois (entière, début ou fin
   un peu coupés) et les probabilités sont moyennées.
   Les signes qui se font de la même façon en ASL (`cat` et `kitty`) sont appris comme un seul signe.
3. Entraînement (`scripts/train_recognizer.py` : ~1 min pour 21 signes, ~30 min pour 80 signes sur CPU) avec des gestes **abîmés exprès**
   pour ressembler à une vidéo perso : plus lent / plus rapide, répété 1 à 3 fois avec des pauses,
   caméra penchée, bruit, début et fin coupés.
   Les angles sont calculés une seule fois, les variations sont faites directement sur eux :
   8 fois plus rapide qu'au début (Lolo, 80 signes : 77 min avec l'ancienne version).
4. Réglages automatiques selon le nombre de signes : jusqu'à 30 signes, 40 époques et seuil 40 % ;
   au-delà, 80 époques et seuil 30 % (voir « Avec 80 signes »). Modifiables : `--epochs`, `--seuil`.
   Si la meilleure probabilité est sous le seuil, le coach juge quand même le signe le plus probable,
   mais prévient que le jugement est à prendre avec prudence.

Le modèle n'est **pas** dans git (dossier `models/`, comme les données) : chacun l'entraîne une fois.

## Ce qu'on a mesuré
Natifs jamais vus pendant l'entraînement (20 % de chaque signe mis de côté) :

| Méthode | Bon signe (top 1) | Bon signe dans le top 3 |
|---|---|---|
| Zones normales du coach (une par signe) | 30 % | — |
| Plus proche voisin DTW | 79 % | — |
| Réseau SignNet, première version | 84,8 % | 92,6 % |
| **SignNet 2 fois plus grand, 40 époques, 4 lectures (retenu)** | **86,4 %** | **93,4 %** |
| SignNet retenu, natifs mis au format vidéo perso (lent, répété, pauses) | 84,8 % | 93,0 % |
| SignNet + vérification des 3 candidats par leurs coaches | 84 % (pas mieux) | — |

La vérification par les coaches a été essayée car elle semblait « intelligente » : chaque coach dit
si le geste est typique de son signe. Mesuré sur 240 gestes : elle n'améliore rien, car un coach juge
la qualité d'un signe, pas la différence avec les autres (le coach fireman trouve le bye de Lolo
conforme). Écartée.

Signe **inconnu** (4 signes retirés de l'entraînement, présentés ensuite) :

| Seuil | Signe inconnu refusé | Signe connu accepté |
|---|---|---|
| 0,4 (retenu) | 49 % | 85 % |
| 0,5 | 65 % | 79 % |

Un signe inconnu est donc souvent pris pour un signe connu : l'interface affiche toujours la
confiance et les 2 signes suivants, pour que l'on sache quand se méfier.

## Avec 80 signes (machine de Lolo)
Première version : 77 min d'entraînement, perte finale 1,48 (réseau trop petit). La vidéo drink de
Lolo est sortie kitty 22 %, cat 21 %, drink 18 % (kitty et cat : même geste, désormais regroupés).

Version 2 (réseau 2× plus grand, 40 époques), `--eval` chez Lolo, 76 signes connus, 5 300 gestes :

| | Bon signe | Dans le top 3 |
|---|---|---|
| Natifs jamais vus | 78,1 % | 91,1 % |
| Format vidéo perso | 77,3 % | 91,6 % |

| Seuil | Signe inconnu refusé | Signe connu accepté |
|---|---|---|
| 0,3 (retenu pour 80 signes) | 65 % | 80 % |
| 0,4 | 78 % | 69 % |
| 0,5 | 87 % | 56 % |

Avec 80 signes la confiance se répartit sur plus de choix : au seuil 0,4, 31 % des bons signes
étaient signalés « peu de confiance ». Le seuil ne bloque rien (il affiche un avertissement), d'où 0,3.
La vidéo drink de Lolo : **drink 53 %**, cat 6 %, old 5 %, puis jugée incertain (p = 0,18), comme avant.

La perte baissait encore à la 40e époque (1,07) : 80 époques par défaut au-delà de 30 signes.
Vérifié sur 21 signes que 80 époques n'abîment rien (bon signe 86,4 % dans les deux cas, format
vidéo perso 84,8 → 85,6 %). Le gain à 80 signes reste à mesurer chez Lolo.

## Position par rapport au visage et mouvement (version 3)
L'entraînement à 80 époques n'a rien apporté chez Lolo (77,5 % contre 78,1 %), et la perte restait
haute même sur les gestes d'entraînement : il manquait de l'information, pas du temps. Beaucoup de
signes ASL ont presque la même forme de main et ne diffèrent que par l'endroit touché près du
visage, ou par la direction du mouvement. Deux ajouts :

- **Bouts du pouce et de l'index par rapport à la bouche** (points 9 et 10 de la pose MediaPipe,
  présents dans Kaggle et dans les vidéos perso), dans le repère des épaules, en largeurs d'épaules.
  Stockés dans `data/processed/<signe>_face.npz` par `build_signs.py` : il faut reconstruire les
  signes une fois (`--refaire`). Sans ces fichiers, la reconnaissance marche comme avant.
- **Direction et vitesse du poignet** : dérivée de son emplacement, calculée après la mise à 32
  instants, donc indépendante de la vitesse d'exécution.

Mesure du mouvement sur 21 signes (le visage ne peut pas être mesuré ici, faute des fichiers
Kaggle d'origine), trois tirages des natifs mis de côté :

| Tirage | Sans mouvement | Avec mouvement |
|---|---|---|
| 0 | 86,4 % (vidéo perso 84,0 %) | 88,5 % (vidéo perso 88,1 %) |
| 1 | 85,0 % | 85,3 % |
| 2 | 83,6 % | 83,6 % |

Gain petit (+0,8 point en moyenne), jamais de perte : gardé.

Résultat chez Lolo, 80 signes, visage + mouvement (`--eval`, 5 300 natifs jamais vus) :

| | Avant (v2) | Visage + mouvement (v3) |
|---|---|---|
| Bon signe | 78,1 % | **83,2 %** |
| Dans le top 3 | 91,1 % | **94,0 %** |
| Format vidéo perso | 77,3 % | **83,8 %** |
| Seuil 0,3 : inconnu refusé / connu accepté | 65 % / 80 % | **75 % / 83 %** |

+5 points, alors que le mouvement seul en apporte moins d'un : l'essentiel vient de la position par
rapport à la bouche. Le refus des signes inconnus progresse aussi : le seuil 0,3 reste le bon.

## Montée et descente de la main (version 4)
Après le visage, la vidéo drink de Lolo est tombée de drink 53 % à « food » 10 % (drink 19e).
`scripts/diagnose_recognition.py` (chez Lolo) : en moyenne sur sa vidéo, le pouce est 0,59 largeur
d'épaules sous la bouche, contre 0,08 chez les natifs. Sa vidéo montre la main qui monte du repos,
boit, puis redescend ; les clips des natifs commencent main déjà levée. Avec la position par rapport
à la bouche, ces trajets comptent beaucoup.

Deux correctifs mesurés (21 signes, natifs jamais vus, trois formats ; « repos » = format vidéo perso
+ montée depuis le repos et descente, simulées) :

| | natif | vidéo perso | repos |
|---|---|---|---|
| Avant | 81,3 % | 81,0 % | 73,6 % |
| Recherche du meilleur passage dans la vidéo | 81,7 % | 79,9 % | 78,2 % |
| **Apprendre aussi des gestes avec montée et descente (retenu)** | **82,4 %** | **81,3 %** | **77,5 %** |
| Les deux | 83,8 % | 79,6 % | 78,5 % |

La recherche du meilleur passage aide sur « repos » mais fait perdre en « vidéo perso » et rend le
modèle trop sûr de lui quand il se trompe (bye de Lolo : brown 75 %) : désactivée. Le nouvel
apprentissage ne fait rien perdre : retenu. Le gain doit être plus fort à 80 signes avec le visage.

Au passage : écart type plancher (0,05) dans la normalisation, pour qu'une caractéristique presque
constante ne prenne pas des valeurs énormes une fois la main déplacée.

## Apprendre à partir de vos vidéos (version 5)
Les natifs de Kaggle ne signent pas tous comme Lolo (bye : grand balancement du bras, doigts tendus ;
drink : main à la bouche un instant seulement). Le modèle peut maintenant s'adapter à l'utilisateur :

1. Dans l'interface, après le jugement, « 3. Aider le coach à vous reconnaître » : choisir le signe
   vraiment fait, puis « Enregistrer cette vidéo ». Seuls les points (main, épaules, bouche) sont
   gardés, dans `data/perso/<signe>/` sur le PC (jamais sur git).
2. Bouton « Adapter la reconnaissance à mes vidéos » (barre de gauche), ou
   `python scripts/adapt_recognizer.py` : quelques minutes sur CPU.

Comment : une copie du modèle continue son apprentissage à faible vitesse, sur les vidéos perso
(25 % des exemples vus, avec les mêmes variations : vitesse, montée depuis le repos...) mélangées à
40 natifs par signe rejoués, pour ne pas les oublier. Le modèle de base n'est pas touché ; le modèle
adapté (`models/reconnaissance_perso.pt`) est utilisé tant qu'il est plus récent que le modèle de base.
Pour revenir en arrière : supprimer ce fichier.

Mesure (21 signes, natifs mis de côté ; vidéos de Lolo coupées en deux, apprentissage sur la 1re
moitié, test sur la 2e) :

| | Natifs jamais vus | bye de Lolo, 2e moitié | drink de Lolo, 2e moitié |
|---|---|---|---|
| Modèle de base | 82,4 % | 7e (brown en tête) | 1er, 44 % |
| Adapté à 1 demi-vidéo par signe | 82,0 % | **2e**, 11 % | 1er, 44 % |

Les natifs ne sont pas oubliés. Avec une seule demi-vidéo, bye remonte du 7e au 2e rang sans encore
passer en tête : il faut plusieurs vidéos par signe (3 à 5, filmées à des moments différents).

![Aider le coach à vous reconnaître](img/interface_perso.png)

## Vraies vidéos webcam : ASL Citizen (en cours)
Pour ne pas dépendre des vidéos de Lolo : ASL Citizen (Microsoft, 2024), environ 83 000 vidéos webcam
de 52 signeurs sourds ou expérimentés, filmées avec leur accord, gestes complets (main qui monte et
redescend), découpées par signeur en train / val / test.
Licence Microsoft Research : recherche non commerciale, pas de redistribution : vidéos et points
restent sur le PC (`data/asl_citizen/`, hors git). Zip de 42,8 Go, téléchargé par l'utilisateur.

`scripts/asl_citizen.py` :
- `--inspecter` : découpages et signes en commun avec `data/processed` ;
- `--extraire` : lit seulement les vidéos de nos signes, directement dans le zip, et garde les points
  (main, épaules, bouche) ; reprise automatique après une coupure ;
- `--mesurer` : précision sur les signeurs « test », jamais vus.
Puis `train_recognizer.py --citizen` ajoute les signeurs « train » et « val » à l'entraînement
(chaque vidéo comptée 3 fois, `--citizen-poids`). Ne pas combiner avec `--eval` : les copies
fausseraient la mesure Kaggle ; la vraie mesure est `asl_citizen.py --mesurer`.

Extraction chez Lolo : 72 signes trouvés (65 sous le même nom, 6 par correspondance : food = EAT,
mom = MOTHER, look = LOOKAT, shhh = SSHH, nuts = NUT, eye = EYES), 2 692 vidéos, 2 631 exploitables
(98 %), 80 min de calcul.

**Mesure de référence (modèle entraîné sur Kaggle seulement), signeurs « test » jamais vus,
1 035 vidéos webcam : 68,2 % bon signe, 82,3 % dans le top 3** (contre 83,2 % sur les clips Kaggle).
Moins bien reconnus : pencil 0/11, pretend 0/11, closet 2/23, listen 1/11, cry 7/45, pen 3/12.

**Après `train_recognizer.py --citizen` (mêmes 1 035 vidéos test, signeurs jamais vus) :
83,1 % bon signe (+14,9), 93,9 % dans le top 3 (+11,6).** Le modèle reconnaît maintenant les
vraies vidéos webcam aussi bien que les clips Kaggle. Restent difficiles : pretend 1/11, pencil 4/11,
pen 5/12 (pen et pencil se ressemblent), listen 6/11 et hear 13/22 (tous deux à l'oreille).
Pas de vidéos générées par IA : les mains et les doigts y sont encore mal dessinés.

## Plus de signes : ASL Citizen seul
L'archive Kaggle de Lolo ne contient que 80 signes. Pour aller vers ~200 signes, on ajoute les
signes les plus fournis d'ASL Citizen qui ne sont pas déjà chez nous (`asl_citizen.py --extraire
--ajouter 120`), en écartant les noms qui regroupent plusieurs variantes (GLASS1, GLASS2...).
Un signe présent seulement dans ASL Citizen est reconnu et jugé s'il a au moins 15 vidéos de
signeurs train/val ; son juge prend ces signeurs comme modèles (pas d'onglet « geste de natif »
pour lui). `--mesurer` donne la précision séparément pour les signes Kaggle + webcam et webcam seuls.

Résultat chez Lolo, 190 signes ayant des vidéos test (198 reconnus), 2 591 vidéos test :
68,5 % bon signe, 83,1 % top 3. Signes Kaggle + webcam : 80,7 % (avant : 83,1 % avec 72 signes) ;
signes webcam seuls (119) : 60,4 %. Ancien modèle gardé : `models/reconnaissance_79signes.pt`.

Pistes pour les nouveaux signes : ils ont environ 18 vidéos d'entraînement contre plusieurs
centaines pour les signes Kaggle ; le modèle les voit donc rarement. `train_recognizer.py
--equilibre 0.5` tire plus souvent les gestes des signes peu fournis (poids 1 / n^0,5).
`--mesurer` affiche maintenant les confusions les plus fréquentes et la précision selon le
nombre de vidéos d'entraînement du signe, pour savoir si le manque d'exemples est la cause.

## Sur les vidéos de Lolo
| Vidéo | Proposé | Réalité |
|---|---|---|
Modèle retenu, 21 signes :

| Vidéo | Proposé | Réalité |
|---|---|---|
| drink (à vide, 3e essai) | **drink 57 %**, listen 5 %, sleepy 4 % | ✅ drink |
| drink (2e essai, bouteille) | nuts 18 %, sleepy 10 %, listen 10 % → « peu de confiance » | ❌ drink |
| bye | fireman 37 %, brown 14 %, bye 13 % → « peu de confiance » | ❌ bye (3e) |

Pourquoi « bye » échoue : le bye de Lolo (4 allers-retours, main ouverte près de l'épaule) ressemble
davantage aux fireman des natifs qu'à leurs bye. Vérifié de trois façons :
- en faisant voter le réseau sur des morceaux de la vidéo (20, 28, 40 images) : fireman à chaque fois ;
- avec la distance DTW aux natifs : brown, fireman, pretend avant bye ;
- avec les coaches eux-mêmes : le coach **fireman** juge ce bye « conforme » (p = 0,79), le coach bye
  aussi (p = 0,52). Les deux signes se recouvrent pour cette vidéo, aucune méthode ne peut trancher.

Conclusion honnête : la reconnaissance propose, l'utilisateur confirme. Ce n'est pas un défaut caché :
c'est la limite de 21 signes appris sur des natifs qui ne signent pas tous comme Lolo.

## Pistes
- Apprendre des vidéos confirmées par l'utilisateur (personnalisation).
- Plus de signes et plus de signeurs (archive Kaggle complète, comme pour l'encodeur).
- Ajouter le mouvement du poignet (vitesse, direction), aujourd'hui seulement sa position.


## Rééquilibrage, puis paires de signes qui se confondent

`--equilibre 0.5` (chez Lolo, 198 signes) : nouveaux signes 60,4 → 65,1 %, anciens 80,7 → 80,5 %,
ensemble 68,5 → 71,2 % (top 3 84,1 %). Gardé.

Erreurs restantes les plus fréquentes : duck→goose, hear→ear, pretend→mouse, brave↔health,
listen→hear, home↔kiss, penny→think. Beaucoup de ces paires sont **presque le même geste**
en ASL (hear/ear : l'index vers l'oreille ; home/kiss : bout des doigts à la bouche puis à la
joue ; brave/health : mêmes mains, même trajet). Aucun réglage du modèle ne les départagera
de façon fiable : seul le contexte le fait. Elles restent dans le top 3.

Piste « plusieurs réseaux qui votent » (`--reseaux 3`) : testée sur 21 signes, +1,2 point avec
toutes les vidéos, −1,5 avec 20 vidéos par signe (bruit de mesure) : pas de gain net, non retenue.

Ce qui manque vraiment : **l'autre main**. Seule la main principale est suivie, alors que
beaucoup de signes se font à deux mains (alarm : l'index tape la paume de l'autre main, confondu
avec brown qui se fait à une main). Avant de refaire l'extraction ASL Citizen (plusieurs heures),
`scripts/experience_deux_mains.py` mesure le gain sur les fichiers Kaggle, qui contiennent déjà
les deux mains : 2 points de plus (poignet et bout de l'index de l'autre main, repère des
épaules, main absente = au repos), deux modèles identiques comparés sur des personnes jamais vues.

Résultat chez Lolo (80 signes Kaggle, 12 000 fichiers, 4 personnes de test) : l'autre main est
visible moins de la moitié du temps pour **les 80 signes** ; une main 65,4 %, deux mains 65,7 %.
Le code n'est pas en cause (testé sur des fichiers où l'autre main est présente) : les vidéos
Kaggle sont filmées au téléphone, souvent tenu dans l'autre main, qui n'apparaît presque jamais.
Kaggle ne peut donc pas répondre à la question.

Test sur ASL Citizen (webcam, les deux mains libres), à petite échelle d'abord :
`asl_citizen.py --extraire --deux-mains` extrait seulement 32 signes (les paires les plus
confondues + des signes à deux mains, liste `SIGNES_2MAINS`) dans `data/asl_citizen_2mains/`,
en suivant les deux mains (`video_to_dataframe(num_hands=2)` : deux pistes suivies d'une image
à l'autre, doublons ignorés, étiquette gauche/droite votée par piste, car MediaPipe se trompe
souvent d'étiquette). Puis `experience_deux_mains.py --citizen` compare une main / deux mains
sur les signeurs de test officiels, 3 entraînements additionnés pour limiter le bruit.

Résultat chez Lolo (31 signes, 1 188 vidéos, signeurs de test, 3 entraînements additionnés) :

| | ensemble | signes à deux mains (16) | signes à une main (15) | top 3 |
|---|---|---|---|---|
| une main | 77,1 % | 76,9 % | 77,4 % | 96,2 % |
| deux mains | **82,5 %** | **84,7 %** | 79,6 % | 97,1 % |

Gains : boxing +22, creditcard +19, pen +17, alarm +17. Pertes : up −11, penny −7 (bruit
probable, signes à une main). Piste retenue : l'autre main est ajoutée pour tous les signes.

## Deux mains pour tous les signes

- **Données** : `build_signs.py --refaire` écrit `<signe>_other.npz` (mêmes séquences Kaggle
  qu'avant) ; `asl_citizen.py --extraire --deux-mains --tous` extrait tous les signes déjà dans
  `data/asl_citizen/` vers `data/asl_citizen_2mains/` (26 points), en reprenant les vidéos déjà faites.
- **Entraînement** : `train_recognizer.py --citizen --equilibre 0.5 --deux-mains` (26 points).
- **Piège Kaggle / webcam** : Kaggle ne montre presque jamais l'autre main, les vidéos webcam
  souvent. Le modèle pourrait apprendre « autre main visible = vidéo webcam » au lieu du geste.
  Parade : l'autre main est **cachée** (position de repos) dans 30 % des exemples d'entraînement
  (`HIDE_OTHER`) ; le modèle doit donc aussi reconnaître sans elle. Mesure : `asl_citizen.py
  --mesurer --deux-mains` donne aussi le résultat avec l'autre main cachée ; s'il s'effondre
  sous le modèle à une main, le modèle dépend de la présence de l'autre main.
- **Application** : si le modèle a 26 points, la vidéo est lue avec les deux mains suivies
  (`video_to_dataframe(num_hands=2)`). Le juge (coach) reste sur la main principale ; l'autre main
  ne comble pas un trou de détection de la main qui signe (`_main_hand_rows`).
- **Vidéos perso** : celles enregistrées avant (24 points) ne servent plus à l'adaptation ; il faut
  les ré-enregistrer depuis l'interface.

Résultat chez Lolo (198 signes, 2 591 vidéos test, même extraction à deux mains pour les deux modèles) :

| modèle | ensemble | top 3 | Kaggle + webcam (71) | webcam seuls (119) | autre main cachée |
|---|---|---|---|---|---|
| une main (`reconnaissance_198signes_equilibre.pt`) | 70,2 % | 82,1 % | 81,5 % | 62,7 % | (70,2 %) |
| **deux mains** | **73,6 %** | **86,1 %** | **82,3 %** | **67,7 %** | 69,1 % (Kaggle + webcam 79,6 %) |

Gardé. Autre main cachée, le modèle à deux mains perd 4,5 points mais reste à 1 point du modèle
à une main : il s'appuie sur le geste de l'autre main sans s'effondrer quand elle n'est pas vue.
Entraînement : 2 381 s (40 min). Confusions restantes : surtout les paires presque identiques
(duck/goose, hear/ear/listen, brave/health, home/kiss, pretend/mouse) ; calltty→closet et
zoomoff→closet sont nouvelles et à surveiller.

## Essayer l'application sans se filmer

`asl_citizen.py --copier-test boxing,alarm,...` copie une vidéo de signeur **de test** (jamais
vu à l'entraînement) par signe dans `C:\Users\user\Videos\gesture_coach_test`, nommée
`citizen_test__<signe>__<signeur>.mp4`. Les vidéos restent sur le PC (licence : pas de
redistribution). L'application reconnaît ce préfixe et ne propose pas de les enregistrer comme
vidéos perso : sinon l'adaptation apprendrait la façon de signer d'un autre que l'utilisateur,
et ces signeurs de test entreraient dans l'entraînement (mesures faussées).

## Signes presque toujours ratés : diagnostic

`scripts/diagnose_signes.py --signes gone,university,...` : pour chaque signe, les variantes
ASL Citizen regroupées sous ce nom, les vidéos perdues à l'extraction, la précision sur ses propres
vidéos d'entraînement (appris ou pas), ce que le modèle propose en test, le signe de la vidéo
d'entraînement la plus proche (confusion « honnête » si c'est un autre signe), durée et part
d'images avec l'autre main. But : trouver la cause avant tout nouvel entraînement.

Résultat chez Lolo (gone, university, videophone, zoomoff, pretend, sink) : l'extraction n'est
pas en cause (au plus 1 vidéo perdue par signe), et chaque signe est **appris presque
parfaitement** sur ses vidéos d'entraînement (17/18 à 21/21) mais raté chez les signeurs de test
(0/11 à 2/14) : le modèle retient les ~18 signeurs d'entraînement au lieu du geste. Confusions
nettes : zoomoff → closet (6/13), pretend → mouse (7/11). La vidéo d'entraînement la plus proche
est plus souvent du bon signe que le modèle pour university (7/14 contre 1/14), gone, pretend et
sink, pas pour videophone (1/14).

Piste sans réentraînement : `src/neighbors.py`, vote des plus proches vidéos d'entraînement
mélangé au modèle (poids 0,3 fixé d'avance, température fixée sans les étiquettes). Comme ces six
signes ont été choisis parce qu'ils échouent, le gain doit se voir sur **tous** les signes :
`asl_citizen.py --mesurer --deux-mains --voisins 0.3`.

Résultat du vote chez Lolo : 73,6 → 73,7 %, aucun changement sur les six signes : bruit, non activé.

## Entraînement robuste aux signeurs (`--robuste`)

Le modèle retient les signeurs d'entraînement. Deux ajouts à l'entraînement, réglés d'avance
(pas sur les signeurs de test) :
- **décalage « signeur »** (`_style`, une vidéo sur deux) : à chaque caractéristique, un décalage
  constant sur toute la vidéo, d'une demi-variation naturelle entre vidéos d'un même signe
  (`STYLE = 0.5`), et une amplitude des emplacements de 0,85 à 1,15. Le bruit image par image
  existant n'imitait pas ces différences durables (doigts un peu plus pliés, main plus haute) ;
- **mélange de deux vidéos du même signe** (`MIX_SAME = 30 %`), mises à la même durée : un
  signeur « intermédiaire » de plus. L'autre main n'est ni décalée ni mélangée (position de
  repos gardée exacte).
Sur 21 signes Kaggle (découpage au hasard, pas par signeur) : 88,1 → 87,2 %, neutre. La vraie
mesure est sur les signeurs de test ASL Citizen, à comparer au modèle à deux mains : 73,6 %
(anciens 82,3 %, nouveaux 67,7 %, top 3 86,1 %).

Résultat chez Lolo (mêmes 2 591 vidéos test) :

| modèle | ensemble | top 3 | Kaggle + webcam | webcam seuls | autre main cachée |
|---|---|---|---|---|---|
| deux mains | 73,6 % | 86,1 % | 82,3 % | 67,7 % | 69,1 % |
| **deux mains + `--robuste`** | **78,0 %** | **90,3 %** | 81,8 % | **75,5 %** | 72,1 % |

Gardé (`models/reconnaissance_198signes_robuste.pt`). Les nouveaux signes gagnent 7,8 points,
les anciens restent stables (−0,5). Signes difficiles : university 1 → 5/14,
zoomoff 2 → 4/13, pretend 2 → 3/11. Restent surtout les paires presque identiques (kiss/home,
brave/health, duck/goose, mouse/pretend). Le mélange de vidéos peut baisser les confiances :
`--mesurer` affiche maintenant la part de vidéos sous le seuil (où l'application demande le
signe) et la précision quand elle est sûre / quand elle hésite, à titre descriptif (le seuil
n'est pas réglé sur les signeurs de test).

Hésitations du modèle robuste (2 591 vidéos test, descriptif) :

| seuil | vidéos où l'application demande le signe | bon signe quand sûre | quand elle hésite |
|---|---|---|---|
| 0,20 | 20,6 % | 86,4 % | 45,8 % |
| **0,30 (gardé)** | 31,9 % | **89,3 %** | 54,0 % |

Seuil 0,30 conservé : quand l'application affirme un signe, elle a raison 9 fois sur 10 ; quand
elle hésite, la réponse n'est juste qu'une fois sur deux, et demander le signe évite un jugement
sur le mauvais signe. Essai des 10 vidéos copiées : 8/10, 3 hésitations, 7/7 justes quand sûre.

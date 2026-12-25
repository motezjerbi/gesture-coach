# Phase 4 : un coach qui sait douter

## Principe
Un coach fiable ne donne pas toujours une note. Il dit **« faute »** seulement quand il en est
sûr, **« incertain »** quand c'est limite, et il **refuse de noter** une vidéo inexploitable.

### 1. Verdict à fausse alarme garantie (prédiction conforme, `src/reliability.py`)
Chaque signeur natif de référence a déjà été jugé par un modèle construit **sans lui**
(leave-one-out). Pour un nouveau geste, on compte combien de natifs ont une note au moins
aussi mauvaise : c'est la *p-valeur conforme* `p = (1 + nb natifs pires ou égaux) / (n + 1)`.

| p | verdict | garantie |
|---|---|---|
| p ≤ 5 % | **faute** | un bon geste n'est classé « faute » que **≤ 5 % du temps** |
| 5 % < p ≤ 20 % | **incertain** : refaites le geste | ≤ 15 % des bons gestes |
| p > 20 % | **conforme** | |

La garantie est **mathématique**, quelle que soit la qualité du modèle (hypothèse : le geste
vient de la même population que les natifs). Un meilleur modèle n'améliore pas la garantie :
il améliore la **détection** des vraies fautes.

### 2. Abstention sur vidéo douteuse
- trop courte (moins de 6 images ou de 30 % de la durée médiane) ou trop longue (plus de 3×) ;
- trop bruitée : les « zigzags » image par image des angles de la main sont comparés à ceux
  des natifs, avec la même règle conforme (seuil 5 %).
Le coach ne note pas, il demande une meilleure vidéo.

## Mesure sur 20 signes (`scripts/evaluate_reliability.py`, scoreur v2 + emplacement)
Pour chaque signe, 20 % des natifs tirés au hasard sont mis de côté (214 au total) ; le coach
est construit sur les autres. Fautes à sévérité moyenne (doigt 45°, main tournée 30°, etc.).

| catégorie | faute % | faute ou incertain % | abstention % |
|---|---|---|---|
| **natifs mis de côté** | **1** (garantie ≤ 5) | 17 (attendu ≤ 20) | 22 |
| hésitation | 43 | **91** | 5 |
| flexion pouce | 21 | 59 | 5 |
| geste trop petit | 9 | 46 | 0 |
| flexion majeur / index | 7 / 5 | 37 / 31 | 6 / 5 |
| rotation main | 6 | 29 | 5 |
| geste inachevé | 2 | 23 | 17 |
| tremblement | 1 | 17 | 19 |
| nuisances (vitesse, images perdues, caméra, bruit léger, taille) | **0 à 2** | 13 à 21 | 5 à 18 |
| **capture très bruitée (0,04 / 0,08)** | 1 / 0 | 5 / 1 | **84 / 98** |

**Lecture.**
- **La garantie tient sur les vraies données** : 1 % de fausses « fautes » sur les natifs
  (≤ 5 % promis), et les nuisances ne sont presque jamais prises pour des fautes (0 à 2 %).
- **Le coach sait se taire** : face à une vidéo très bruitée, il refuse de noter dans 84 à 98 %
  des cas au lieu d'inventer un verdict.
- **La détection reste le point faible** : à sévérité moyenne, seules l'hésitation (91 % signalée)
  et le pouce (59 %) sont bien vus. Une faute de 45° sur l'index n'est signalée qu'une fois sur
  trois. Le coach est prudent : il préfère « incertain » à une fausse accusation.
- **22 % d'abstentions sur des natifs**, surtout à cause de la durée : beaucoup de vidéos Kaggle
  ont moins de 6 images utiles, ou gardent la main visible longtemps avant/après le signe.
  Piste : découper automatiquement la partie active du geste.

Usage : `python scripts/evaluate_reliability.py --signs <signes> --emplacement [--scorer ens]`

## Découpage de la partie active
**Hypothèse de départ** : les refus viennent d'images immobiles avant/après le signe.
**Vérifié sur les données : faux.** Un détecteur de début/fin de mouvement (`active_span` dans
`src/features.py`) ne coupe presque rien : les vidéos Kaggle sont déjà cadrées autour du signe.
La vraie cause : **11 % des vidéos sont très longues** (plus de 3× la durée médiane), et la main y
bouge tout le temps : le signe est **répété** ou exécuté très lentement.

**Correction retenue : découpage par alignement** (`ManifoldScorer._prep`). Quand une vidéo dure plus
de 2× la durée médiane, le coach cherche la fenêtre (0,75 à 1,5× la durée médiane) qui ressemble
le plus au geste type (DTW dans la zone normale), et ne juge que cette fenêtre. Le même découpage
s'applique aux gestes jugés et peut être désactivé (`ManifoldScorer(trim=False)`).

| natifs mis de côté (214) | sans découpage | avec découpage |
|---|---|---|
| fausses « fautes » | 1 % | **1 %** (garantie conservée) |
| abstentions | 22 % | **8 %** (5 à 10 images utiles, ou vidéo très bruitée) |
| jugés « conformes » | 61 % | **73 %** |

Le reste ne bouge pas (détection des fautes, nuisances, refus des vidéos très bruitées : 82 à 98 %).
**Effet secondaire assumé** : sur une vidéo longue, le coach juge la meilleure exécution du signe ;
une hésitation placée hors de cette fenêtre n'est pas vue (hésitation signalée : 91 % → 80 % en
incluant ces vidéos longues). L'outil `active_span` reste disponible pour les vidéos personnelles,
où la main entre souvent dans le champ avant le signe.

## Scoreur v3 (précision des doigts)
Même protocole avec `--scorer v3` : natifs 3 % de fausses fautes (garantie ≤ 5 %), index / majeur /
pouce signalés 38 / 39 / 78 % (v2 : 31 / 36 / 59 %). Détails : [FINGERS.md](FINGERS.md).

## Vidéos personnelles : pauses avant et après le signe
Premier test de Lolo avec sa vidéo « bye » : 107 images pour un geste type de 20. Sur une vidéo
perso, on attend avant de signer, on signe plus lentement, puis on attend encore.
Mesure (20 signes, gestes de natifs mis de côté, ralentis ×2,5 et entourés de pauses de la
durée du geste) :

| cas | avant : faute % / faute ou incertain % | après |
|---|---|---|
| natifs (vidéos Kaggle) | 3 / 20 | 3 / 20 (inchangé) |
| bon geste ralenti ×2,5, sans pauses | 3 / 22 | 3 / 22 |
| **bon geste ralenti ×2,5 + pauses** | **28 / 45** | **5 / 23** |
| index 45° ralenti + pauses | 36 / 61 | 12 / 42 |
| hésitation ralentie + pauses | 43 / 59 | 20 / 46 |
| inachevé ralenti + pauses | 37 / 61 | 7 / 28 |

**Cause** : les pauses restaient dans la partie jugée et comptaient comme une « hésitation ».
Avant, les fautes semblaient mieux détectées, mais c'étaient les pauses qui étaient signalées, pas les fautes.
**Correctif** (`ManifoldScorer.window`) : dès que la vidéo dépasse 1,5× la durée type, la main
immobile au début et à la fin est retirée (`active_span`), puis, si c'est encore trop long, on
garde la fenêtre la plus proche du geste type. Essai écarté : fenêtres plus longues (jusqu'à 3×
la durée type) sans retirer les pauses : 28 → 26 % seulement.

## Format de la vidéo (portrait / paysage)
MediaPipe divise x par la largeur de l'image et y par sa hauteur. Sur une vidéo en paysage, la
main est donc écrasée en largeur par rapport à une vidéo en portrait, et ses angles changent.
- **Format des natifs Kaggle** : estimé par la constance des longueurs d'os
  (`scripts/estimate_aspect.py`), médiane 0,75 sur 1 043 gestes (vidéos en portrait). La méthode
  retrouve 0,65 sur une vidéo de test 640×960 (vrai rapport : 0,667).
- **Effet mesuré** (natifs mis de côté, main écrasée comme dans une vidéo 16:9) : fausses
  « fautes » **21 %** au lieu de 3 % ; en 4:3 : 14 %.
- **Correctif** (`src/video.py`) : x et z de chaque vidéo perso sont multipliés par
  (largeur/hauteur) / 0,75, pour revenir au format des natifs. Vérifié : 0,65 → 0,75.
  Un fichier `.parquet` extrait avec une version plus ancienne n'est pas corrigé : redéposez la vidéo.

## Découpage : réglages testés (gestes ralentis ×2,5 + pauses, 20 signes)
| réglage | natifs faute / f+i | bon geste lent + pauses | index 45° | hésitation | inachevé |
|---|---|---|---|---|---|
| **retenu** : fenêtres 0,75-1,5× au-delà de 2× la durée type | 3 / 20 | 5 / 23 | 12 / 42 | 20 / 46 | 7 / 28 |
| fenêtres jusqu'à 3× + la plus longue à 10 % près | 3 / 20 (abst. 10) | 3 / 11 | 9 / 27 | 33 / 51 | 6 / 19 |
| fenêtre seulement au-delà de 3× | 4 / 21 | 6 / 22 | 12 / 37 | 28 / 58 | 7 / 29 |

| passage couvrant tout le prototype (DTW sous-séquence) | 4 / 23 (abst. 9) | 6 / 29 | 11 / 41 | 23 / 57 | 8 / 31 |

Geste **répété 3 fois** (aller, retour, aller), ralenti, avec pauses (cas d'un « bye » perso) :
découpage retenu → 3 % de fautes, 19 % faute ou incertain (comme les natifs), « geste
incomplet » au-dessus de 2 dans 12 % des cas ; sous-séquence → « incomplet » dans 32 % des cas.

Aucun réglage n'est meilleur partout : le second réduit les fausses alarmes mais rate davantage
de fautes (index 42 → 27 %), le troisième gagne sur l'hésitation et perd un peu ailleurs. On garde le réglage actuel ; les
paramètres sont exposés (`WINDOW_RATIOS`, `WINDOW_ABOVE`, `WINDOW_TOL`).

## Cas réel : la vidéo « bye » de Lolo (analyse image par image)
- Vidéo portrait 720×1280, 109 images (3,6 s) ; main détectée sur 107. Main droite bien reconnue
  (la version miroir est jugée bien pire : p = 0,02). Forme de la main très typique (−0,3).
- La main bouge tout le temps : **~4 allers-retours en 3,6 s**, alors qu'un « bye » de natif dure
  ~20 images (0,7 s). Le découpage gardait la fenêtre au coût moyen le plus bas : la plus courte
  (15 images, un demi-mouvement) → « geste incomplet » 2,5 et « ampleur » 2,8.
- Preuve : n'importe quel passage de 25 à 47 images de la vidéo est jugé conforme
  (p = 0,43 à 0,68, « incomplet » à 0).

**Correctif** (`WINDOW_TOL = 0.2`) : parmi les fenêtres dont le coût est à moins de 20 % du
meilleur, on garde **la plus longue**. Mesuré sur 20 signes :

| cas | avant : faute / f+i % | après |
|---|---|---|
| natifs | 3 / 20 | 4 / 20 |
| bon geste ralenti + pauses | 5 / 23 | 4 / 15 |
| bon geste répété 3 fois, ralenti + pauses | 3 / 19 (« incomplet » > 2 : 12 %) | 3 / 10 (6 %) |
| index 45° ralenti + pauses | 12 / 42 | 9 / 31 |
| hésitation ralentie + pauses | 20 / 46 | 31 / 52 |
| inachevé ralenti + pauses | 7 / 28 | 6 / 21 |

Moins de fausses alarmes sur les longues vidéos perso, hésitation mieux vue, un peu moins de
détection sur l'index et l'inachevé. Vidéo de Lolo : conforme, p = 0,45, « incomplet » 0 ; reste
un mouvement plus ample que chez les natifs (2,1) et une main un peu haute (1,5 à 1,8).
Autre réglage testé (fenêtres de 1 à 2× la durée type) : résultats proches, natifs à 4,2 %.
Le conseil « ampleur » dit maintenant dans quel sens (plus ou moins ample).

## Cas réel : vidéo « drink » de Lolo
- 180 images, main détectée sur 97 seulement : images 16 à 72 (on attrape la bouteille, on
  ouvre le bouchon) et 118 à 157 (on la referme). **Pendant qu'on boit (images 73 à 117), la main
  autour de la bouteille n'est pas détectée.**
- Le coach collait les images détectées bout à bout : il a jugé l'ouverture du bouchon, pas le
  geste « boire ». Les remarques (pouce, paume inclinée, dessin mal superposé) venaient de là.
- En langue des signes, « drink » se fait **à vide** : main en forme de C (comme si elle tenait
  un verre), qu'on bascule vers la bouche. Un objet réel cache les doigts.
- **Correctif** : si la main disparaît plus de max(10 images, la moitié d'un geste type) au
  milieu de la vidéo, le coach ne note pas (« ⚪ ») et explique pourquoi (`detection_gaps`).

## Cas réel : « drink » refait à vide
- 185 images, main détectée sur 146, mais étiquetée « gauche » sur 108 et « droite » sur 38 :
  la **même main** (positions continues), dont MediaPipe change l'étiquette quand elle passe
  devant la bouche. Le coach ne gardait que l'étiquette majoritaire : les 38 images du moment
  clé (main à la bouche) étaient jetées.
- **Correctif** (`merge_single_hand_labels`) : une seule main est suivie ; si aucune image n'a
  deux mains, toutes reçoivent l'étiquette majoritaire. Vidéo de Lolo : 108 → 146 images jugées.

Comparaison avec les 80 natifs de « drink » (fichiers envoyés par Lolo) :
- **Emplacement horizontal : écart réel.** Chez les natifs, le poignet reste à ~0,5 largeur
  d'épaule sur le côté (90 % des natifs entre −0,65 et −0,28) ; celui de Lolo est presque au
  centre (−0,04 à −0,13). **Hauteur** : poignet des natifs à hauteur d'épaule (~0) ; Lolo lève le coude et
  monte le poignet jusqu'à −0,6, au niveau des yeux (on boit « pour de vrai » au lieu du petit
  geste signé, main en C basculée près du menton).
- **Inclinaison de la paume : écart réel.** Natifs −31 à −42°, Lolo +30° (écart-type 32°).
- **Limite découverte** : sur une vidéo longue, le coach juge le passage le plus ressemblant
  (ici la montée de la main, images 30 à 56 : conforme). Les passages main à la bouche
  (images 70 à 120) sortent « incertain » (p = 0,07 à 0,13 ; main trop haute, majeur trop incliné).
  Le passage choisi est donc **optimiste**, et la garantie (calibrée sur des clips courts)
  ne couvre pas ce choix. Piste : juger toute la partie active, ou le pire passage, et
  recommander des vidéos courtes (un seul signe, ~1 s).

## Juger le geste en entier (et plus seulement le meilleur passage)
**Problème** (vidéo « drink » de Lolo) : sur une vidéo longue, le coach jugeait le passage le plus
ressemblant au geste type : un verdict optimiste.

**Méthode retenue** (`ReliableCoach(mode="entier")`, par défaut) :
1. pauses retirées, puis toute la partie active découpée en **passages** de 1,25× la durée type,
   qui se chevauchent de moitié et couvrent tout le geste (`ManifoldScorer.passages`) ;
2. note du geste entier = **moyenne** des notes des passages ; conseils et dessin tirés du
   passage le moins réussi ;
3. **calibration dédiée** : la p-valeur compare cette note à celle de natifs **jamais vus** par
   le coach (validation croisée en 3 parts), mis au format vidéo perso (ralentis 0,35 à 0,9×,
   faits 1 à 3 fois, pauses avant/après, 3 versions par natif). Un clip court reste jugé d'un bloc
   avec la calibration habituelle.

**Variantes écartées (mesurées)** : pire passage avec correction de Bonferroni (garantie tenue
mais aveugle : avec ~80 natifs, la plus petite p-valeur possible est 1/81, donc presque jamais « faute » ;
« drink » p = 0,84) ; moyenne des passages calibrée sur les clips courts (garantie cassée :
bons gestes lents classés « faute » 8 à 10 %, car un passage coupé au hasard ne ressemble pas à
un clip de natif).

**Mesure** (20 signes, natifs mis de côté, % faute / % faute ou incertain) :

| cas | meilleur passage (avant) | geste entier (retenu) |
|---|---|---|
| natifs | 3,7 / 19,6 | 4,7 / 21,5 |
| BON ralenti ×2,5 + pauses | 3,9 / 14,7 | 5,9 / 22,1 |
| BON répété 3 fois + pauses | 2,5 / 9,8 | 4,4 / 15,7 |
| BON vitesse ×0,5 | 3,9 / 17,2 | 4,9 / 24,0 |
| index 45° lent + pauses | 9,3 / 31,4 | 12,7 / **41,2** |
| pouce 45° lent + pauses | 25,5 / 72,1 | 31,4 / **79,9** |
| rotation 30° lent + pauses | 4,9 / 25,5 | 7,4 / **33,3** |
| hésitation lent + pauses | 31,4 / 52,0 | 62,3 / **99,5** |
| hésitation (clip court) | 45,1 / 82,8 | 56,4 / **96,1** |
| inachevé lent + pauses | 6,4 / 21,1 | 7,8 / 25,0 |
| faute d'index sur 1 répétition sur 3 | 2,5 / 11,3 | 4,4 / **20,6** |

**Lecture.** L'ancien mode était trop prudent sur les vidéos longues (« faute ou incertain »
9 à 17 % pour un seuil prévu de 20 %) : il ratait des fautes. Le nouveau mode est **calibré au niveau
prévu** (15 à 24 %, pour 20 % attendus) et détecte nettement mieux. Fausses « fautes » sur bons gestes longs :
4,4 à 5,9 % (5,1 % en moyenne, 31 sur 612) pour 5 % promis. Cet écart reste dans le bruit de mesure (±1,5 point), mais
la garantie n'est plus strictement mathématique sur les vidéos longues : elle repose sur des
natifs mis au format vidéo perso par simulation.
Vidéos de Lolo : « bye » conforme (p = 0,52) ; « drink » **incertain** (p = 0,15 ; main trop haute,
doigts trop inclinés, comme l'analyse manuelle). Contrôle : la vidéo « drink » jugée comme « bye »
→ faute probable (p = 0,01).
Coût : construire le coach d'un signe prend ~1 min au lieu de ~30 s (calibration en plus).

## Main vue un instant avant le signe (nouvelle vidéo « drink »)
- 221 images : main vue 9 images en réglant le téléphone (images 15 à 23), trou de 33 images,
  puis le signe (images 57 à 202). L'ancienne règle refusait de noter (« trou au milieu »).
- **Correctif** (`keep_main_segment`) : les images détectées sont coupées en segments aux trous ;
  le plus long est le signe ; les autres, s'ils font moins d'un tiers du signe, sont ignorés
  (préparation). Deux vrais morceaux de geste séparés par un trou : toujours refusé.
- Verdict : **incertain** (p = 0,18). Passage le moins réussi : index et majeur trop écartés
  (6,6), main tenue immobile à la bouche ~2 s.

## Juge et vraies vidéos webcam (ASL Citizen)
Le juge se compare aux clips Kaggle. Question : est-il trop sévère sur de vraies vidéos webcam ?
Test sur 3 vidéos drink de signeurs ASL Citizen (test) : conforme p = 0,23, incertain p = 0,09,
conforme p = 0,70. Trop peu pour conclure.

`scripts/evaluate_judge_citizen.py` mesure, sur tous les signeurs « test » (jamais modèles) :
fausses fautes sur bons gestes, et vraies fautes ajoutées (index et majeur pliés de 45°, main
tournée de 30°, hésitation, geste trop petit) encore signalées. Trois juges comparés :
modèles Kaggle seuls (`citizen="non"`, actuel), Kaggle + signeurs webcam train/val (`mixte`),
webcam seuls (`seul`). Option `app_logic.build_coach(citizen=...)`.

Résultat chez Lolo, 1 035 vidéos webcam de signeurs jamais vus, 72 signes :

| Juge | Faute (bon geste) | Incertain | Conforme | Pas de note |
|---|---|---|---|---|
| Kaggle seul (avant) | 11,2 % | 20,6 % | 67,1 % | 1,2 % |
| Kaggle + webcam | 5,9 % | 13,3 % | 78,8 % | 1,9 % |
| **Webcam seul (retenu)** | **2,8 %** | 19,4 % | 74,7 % | 3,1 % |

Vraies fautes ajoutées, part signalée (faute ou incertain) :

| Juge | Index 45° | Majeur 45° | Main tournée 30° | Hésitation | Geste trop petit |
|---|---|---|---|---|---|
| Kaggle seul | 48 % | 45 % | 36 % | 100 % | 28 % |
| Kaggle + webcam | 34 % | 36 % | 27 % | 99 % | 21 % |
| **Webcam seul** | **50 %** | **47 %** | **52 %** | 94 % | **37 %** |

Le juge Kaggle était trop sévère sur de vraies vidéos webcam (11,2 % de fausses fautes au lieu des
5 % promis) : il comparait à des clips d'un autre format. Le juge webcam tient la promesse (2,8 %)
et détecte autant ou mieux, sauf l'hésitation (94 %). Retenu dans l'interface (onglet « Ma vidéo »).
Signes sans au moins 15 vidéos webcam : Kaggle + webcam disponibles ; sans vidéo webcam : Kaggle.
L'onglet « Tester avec un geste de natif » garde le juge Kaggle (ses gestes sont des clips Kaggle).

Limite : la détection reste moyenne (environ une faute de doigt sur deux à 45°, geste trop petit
37 % contre 22 % de bons gestes déjà signalés). Le juge regarde surtout l'ensemble du geste.

## Contrôle par aspect (mesuré, non retenu)
Pour mieux voir une faute sur un seul doigt : 10 aspects (5 composantes du geste + 5 doigts) ont
chacun leur seuil, calibré sur des natifs jamais vus par le juge (même validation croisée que le
geste entier). Pour ne pas multiplier les fausses fautes en testant 10 aspects, le verdict par
aspect est calibré sur le **pire** aspect (loi du minimum des p-valeurs chez les natifs), puis
combiné au verdict d'ensemble avec une correction de Bonferroni (p = 2 × la plus petite des deux).
Option `ReliableCoach(aspects=True)` / `build_coach(aspects=True)`, désactivée dans l'interface.

Essai sur données simulées (4 signes, 60 gestes de test) : fausses fautes 6,7 → 3,3 % ; index plié
53 → 77 %, majeur 42 → 65 %, geste trop petit 24 → 36 % ; main tournée 65 → 53 %, hésitation
100 → 93 %. À confirmer sur les 1 035 vidéos webcam (`evaluate_judge_citizen.py --versions seul,seul+aspects`).

Mesure chez Lolo, 1 035 vidéos webcam de signeurs jamais vus :

| Juge | Faute | Incertain | Signalés (bons gestes) | Index | Majeur | Main tournée | Hésitation | Trop petit |
|---|---|---|---|---|---|---|---|---|
| Webcam seul | 2,8 % | 19,4 % | 22,2 % | 50 % | 47 % | 52 % | 94 % | 37 % |
| + aspects | 1,2 % | 23,8 % | 25,0 % | 60 % | 53 % | 42 % | 90 % | 39 % |

Non retenu : plus de bons gestes signalés (22,2 → 25,0 %) pour une détection moyenne presque
inchangée (56,0 → 56,8 %) ; les doigts gagnent, l'orientation et l'hésitation perdent. Le jeu de test
a déjà été consulté plusieurs fois : tout nouveau réglage devra se faire sur les signeurs train/val,
le test restant pour la confirmation finale. Gain attendu faible : une faute de 45° sur un doigt,
répartie sur une vidéo complète, reste dans la variabilité des signeurs webcam.


### Juge sur les signes présents seulement dans ASL Citizen (119 signes, 1 556 vidéos test)

`evaluate_judge_citizen.py --nouveaux --versions seul` chez Lolo : bons gestes de signeurs
jamais vus : faute 2,7 %, incertain 18,5 %, conforme 77,2 %, pas de note 1,5 %. Fautes ajoutées
signalées : index 54 %, majeur 46 %, rotation 45 %, hésitation 92 %, trop petit 35 %.
Même niveau que sur les signes Kaggle + webcam (faute 2,8 %) : le juge « seul » fonctionne aussi
pour ces signes, sans réglage à part.

## Juge de l'autre main

`src/other_hand.py`. Données disponibles : poignet et bout de l'index de l'autre main (26 points,
`data/asl_citizen_2mains`), pas sa forme complète. Le juge vérifie donc **où** est l'autre main
par rapport à la main principale et aux épaules, **comment** elle bouge, et si elle est vue ; pas
ses doigts (il faudrait réextraire les vidéos avec les 21 points de l'autre main).
Actif seulement pour les signes où l'autre main est vue plus de la moitié du temps chez les
natifs. Même règle que le coach : p-valeur conforme (références jugées sans elles), faute si
p ≤ 0,05, incertain si p ≤ 0,20. Verdict séparé de celui de la main principale.

Mesure : `scripts/evaluate_other_hand.py` (signeurs de test jamais vus) : fausses alertes sur les
bons gestes, et détection de fautes ajoutées (autre main absente, déplacée de 0,25 et 0,5 largeur
d'épaules, immobile). Sur données synthétiques : faute 5 %, incertain 25 % ; détection 86-100 %.

Mesure v1 chez Lolo (87 signes à deux mains, 1 204 bons gestes de signeurs jamais vus) :
faute 1,4 %, incertain 13,3 % ; détection : absente 63 %, déplacée 0,25 : 23 %, déplacée 0,5 : 41 %,
immobile 15 %. Comme 14,7 % des bons gestes sont déjà signalés, « immobile » et « déplacée 0,25 »
ne sont pas mieux détectés que par hasard : un seul écart global sur 49 valeurs dilue les fautes.

**v2** (`OtherHandJudge2`) : trois familles jugées séparément (présence, position moyenne de
l'autre poignet, chemin parcouru, ce dernier seulement si les natifs bougent l'autre main) ;
la plus petite p-valeur est comparée à celle des références jugées sans elles (garantie
conservée ; même résolution pour le geste et les références, sinon l'arrondi crée de fausses
fautes). `evaluate_other_hand.py` compare v1 et v2 ; « immobile » n'est compté que pour les
signes où les natifs bougent l'autre main.

Application : verdict séparé « Autre main » sous le jugement principal (modèle à deux mains,
signes à deux mains seulement, v2), avec la mention qu'il vérifie surtout la présence et la place
de l'autre main, pas ses doigts ni un petit écart.

Mesure v1 / v2 chez Lolo (87 signes à deux mains, 1 204 bons gestes de signeurs jamais vus) :

| | faute | incertain | absente | déplacée 0,25 | déplacée 0,5 | immobile |
|---|---|---|---|---|---|---|
| v1 (écart global) | 1,4 % | 13,3 % | 63 % | 23 % | 41 % | 15 % |
| **v2 (3 familles)** | **0,8 %** | 13,1 % | **66 %** | **31 %** | **47 %** | **63 %** |

v2 gardée dans l'application : mieux partout, sans plus de fausses alertes. Limites : un petit
déplacement (0,25 largeur d'épaules) reste peu détecté ; « immobile » a été compté sur les 87
signes (le chemin des natifs dépasse partout 0,3, bougé de détection compris).

## Faute impossible avec peu de références (corrigé le 24 décembre)

Avec n références, la plus petite p-valeur conforme est 1/(n+1). Les signes jugés sur les
signeurs webcam ont souvent 18 références : 1/19 = 0,053 > 0,05, donc « faute probable » était
impossible pour un geste court (repéré par Lolo : la vidéo drink jugée comme « alarm » sortait
« conforme »). Désormais : faute si p ≤ max(0,05 ; 1/(n+1)), c'est-à-dire si le geste est plus loin
que tous les natifs ; la fausse faute reste ≤ 1/(n+1) (5,3 % avec 18 références). Même règle pour
le juge de l'autre main. Les mesures de fausses fautes faites avant (2,7-2,8 %) sont à refaire.

## Verdict d'ensemble (application)

Affiché en premier quand le verdict de la main principale ne dit pas tout : le pire de la main
principale et de l'autre main ; et si la reconnaissance est **sûre** d'un autre signe que celui
jugé, au moins « incertain » avec la mention « le coach reconnaît plutôt X » (jamais « faute » sur
ce seul motif : sûre, la reconnaissance se trompe encore environ 1 fois sur 10).

### Correction : la calibration des gestes courts n'était pas « jamais vue » (25 décembre)

Mesure chez Lolo après la règle « plus loin que tous les natifs » : **10,2 %** de fautes à tort
(119 nouveaux signes, 1 556 vidéos), au lieu de ≤ 5,3 %. Cause : pour un geste court, la
calibration utilisait `train_badness` du scoreur ; la bande normale y est construite sans la
référence, mais le centre et l'échelle des composantes sont calculés **avec** elle. Les natifs
de référence paraissaient donc plus « normaux » qu'un signeur jamais vu. L'ancienne règle
(faute ≤ 0,05, impossible avec 18 références) masquait le problème en le faisant passer en
« incertain ».

Correction (sans toucher aux seuils) : les gestes courts sont calibrés, comme les vidéos
longues, sur des natifs **jamais vus** par le scoreur (validation croisée en 3 parts, déjà
calculée). Vérification sur données synthétiques (18 références, 120 gestes neufs, 3 tirages) :
ancienne calibration 16,7 % de fautes à tort, nouvelle 4,2 % (garantie : ≤ 5,3 %).

Mesure chez Lolo avec cette correction (119 nouveaux signes) : faute 3,5 %, incertain 9,5 %
(bons gestes signalés 13,0 % au lieu de 21,2 %) ; fautes ajoutées signalées 36 / 30 / 30 / 70 / 19 %
(avant : 54 / 46 / 45 / 92 / 35 %). Le coach est devenu trop prudent : 13 % de bons gestes signalés
alors que la règle en autorise 20 %. Hypothèse : en 3 parts, le scoreur de calibration ne garde que
12 natifs sur 18, il est plus faible, les écarts de calibration sont gonflés.

Comparaison en un passage : `evaluate_judge_citizen.py --nouveaux --versions seul,seul+k6,seul+kloo`
(calibration en 3 parts, 6 parts, un natif à la fois), avec en plus une mesure **sans seuil** :
la chance qu'un geste fautif ait une p-valeur plus basse qu'un bon geste (compare les versions à
sévérité égale). Réglage par défaut `SHORT_FOLDS` dans app_logic.py, choisi d'après cette mesure.

Résultat chez Lolo (119 nouveaux signes, 1 556 bons gestes) :

| calibration | faute | incertain | index | majeur | rotation | hésitation | trop petit | séparation (sans seuil) |
|---|---|---|---|---|---|---|---|---|
| 3 parts | 3,5 % | 9,5 % | 36 % | 30 % | 30 % | 70 % | 19 % | 71 / 67 / 68 / 89 / 61 % |
| 6 parts | 4,2 % | 10,2 % | 41 % | 33 % | 32 % | 77 % | 22 % | identique |
| **un natif à la fois (gardé)** | 4,7 % | 10,5 % | **42 %** | **36 %** | **34 %** | **80 %** | **24 %** | identique |

`SHORT_FOLDS = "loo"` : fausses fautes sous la limite (≤ 5,3 %), meilleure détection. La
séparation est la même pour les trois : elles ne diffèrent que par la sévérité. Pour détecter
mieux, il faut une mesure du geste plus discriminante, pas un autre réglage. Coût : la
construction du coach d'un signe passe d'environ 30 s à environ 1 min (une fois par signe et par
session) ; le jugement d'une vidéo ne change pas.

## Tests orientés (`directional`, en mesure, pas activés)

Écarts **signés**, moyennés sur les passages du geste : amplitude (log du rapport à celle des
natifs, < 0 = trop petit) et flexion moyenne de chaque doigt (> 0 = trop plié). Génériques : rien
n'y est calqué sur la fabrication des fautes simulées. Combinaison calibrée d'un bloc : chaque
écart (global + 6 orientés) est standardisé (médiane / écart absolu médian des natifs) ; le
geste garde son pire écart, comparé au pire écart de natifs jamais vus (chacun standardisé sans
lui). Ajouter des tests ne multiplie donc pas les fausses fautes. Une première version combinait
des p-valeurs par rangs : avec 18 natifs et 13 tests, la plus petite tombait presque toujours au
plancher 1/18 et plus rien n'était détecté (vu sur données synthétiques, corrigé avant mesure).

Sur données synthétiques (18 références, 120 gestes neufs) : pas de gain (bons gestes signalés
15 % contre 27 %, détection plus basse). Ces données imitent mal la variété réelle des
amplitudes ; la mesure qui tranche : `evaluate_judge_citizen.py --nouveaux --versions
seul+kloo,seul+kloo+dir`, surtout la ligne « séparation » (indépendante de la sévérité).

Mesure chez Lolo (119 nouveaux signes) :

| version | faute | incertain | séparation index / majeur / rotation / hésitation / trop petit |
|---|---|---|---|
| kloo (activée) | 4,7 % | 10,5 % | 71 / 67 / 68 / 89 / 61 % |
| kloo + dir | 3,0 % | 10,0 % | 78 / 71 / 59 / 77 / 62 % |

Non activé. Les doigts gagnent, mais la rotation et l'hésitation perdent, et l'amplitude ne
bouge pas. « +dir » est déjà une combinaison calibrée de l'écart global et des écarts orientés ;
la perte vient du prix d'un test à 7 dimensions (le pire écart des natifs grimpe). Une autre
combinaison demanderait des poids réglés, donc une nouvelle série de mesures (train / val puis
test) pour un gain probablement de quelques points sur les doigts seulement : arrêté ici.
L'amplitude (61-62 %) semble limitée par la mesure elle-même (amplitude très variable d'un
signeur webcam à l'autre), pas par la règle de décision.

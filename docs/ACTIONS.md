# Actions du quotidien

Reconnaît ce que fait chaque personne d'une vidéo : manger, boire, téléphoner, regarder son téléphone,
fumer, lire, se brosser les dents, ou « autre chose ». Indépendant du coach de signes.

## Utiliser
```
python scripts/reconnaitre_actions.py --demo          # 8 vraies vidéos téléchargées
python scripts/reconnaitre_actions.py ma_video.mp4    # ajoutez --strict pour moins de fausses alertes
streamlit run app.py                                  # page « Actions du quotidien » à gauche
```
Aucun réglage : l'application traite de la même façon les personnes proches et éloignées, et compte les personnes.
Sans carte graphique : environ 1 s de calcul par personne et par seconde de vidéo (4 cœurs).

## Comment ça marche
1. Détection des personnes (YOLOX-s), puis suivi par la position et les couleurs des vêtements. Une détection peu sûre
   (reflet, panneau) prolonge un suivi mais ne crée pas de personne ; une personne cachée un instant garde son numéro.
2. Pour chaque personne, un extrait de 2,1 s (16 images) toutes les secondes environ.
3. MViT v2, déjà entraîné sur Kinetics-400, décrit l'extrait. Il n'est pas modifié (sauf modèle réentraîné, voir plus bas).
4. Une couche linéaire apprise ici (`assets/actions_head.npz`, 26 Ko) choisit l'action.
   Sous le seuil de confiance : « incertain ».

## Mesure (25/12/2026)
878 vidéos d'apprentissage et 410 de test, tirées de Kinetics-600. Les vidéos vues par MViT pendant son propre
entraînement sont exclues, et aucune vidéo n'est à la fois en apprentissage et en test. Réglages choisis par
validation croisée sur l'apprentissage. Un extrait central par vidéo, sur la plus grande personne.

| | De près | De loin (personne réduite à 60 pixels) |
|---|---|---|
| Bonnes réponses | 77,3 % | 75,9 % |
| Quand le modèle est sûr | 85,0 % (83 % des vidéos) | 84,4 % (80 %) |
| Fausses alertes sur « autre », mode normal | 20,8 % | 16,7 % |
| Fausses alertes sur « autre », mode strict (0,8) | 7,3 % | 9,4 % |
| Actions trouvées avec le bon nom, normal / strict | 73 / 60 % | 69 / 57 % |

Par action, de près : regarder son téléphone 95 %, boire 90 %, se brosser les dents 88 %, manger 83 %,
téléphoner 73 %, fumer 62 %, lire 61 %.

Le mode strict (0,8) est un choix rond : le tableau montre le compromis, il n'a pas été optimisé sur le test.

## Vraies caméras fixes (26/12/2026)
Mesuré sur MEVA (Kitware, https://mevadata.org, licence CC BY 4.0) : caméras fixes 1080p d'un site d'entraînement,
acteurs ayant donné leur accord. 64 séquences annotées publiées en exemple, soit 236 extraits de 2 s sur 109 personnes.

| Personnes trouvées, selon leur hauteur | Toutes | < 80 px | 80-130 | 130-200 | 200-350 | > 350 |
|---|---|---|---|---|---|---|
| Mode normal | 25 % | 0 | 2 | 24 | 39 | 67 |
| Mode caméra d'alors (avant YOLOX-s) | 61 % | 15 | 61 | 60 | 81 | 75 |

### Apprentissage sur caméras fixes (`scripts/train_camera.py`)
Le mode caméra a sa propre couche (`assets/actions_head_camera.npz`), apprise sur les vidéos de près **et** sur
MEVA : 350 appels, 300 utilisations de l'écran, 200 lectures, 350 autres activités et 515 passants, sur 24 caméras.
Appel et écran y sont réunis en « utiliser son téléphone ». Le mode normal ne change pas.

Mesure croisée : chaque caméra est jugée par une couche qui n'a vu ni cette caméra, ni les mêmes moments (un même
moment est filmé par plusieurs caméras). Cette couche n'apprend que sur la moitié des moments. Les mêmes acteurs
peuvent revenir à d'autres moments. Position de la personne donnée par l'annotation.

| | Couche normale | Couche caméra |
|---|---|---|
| Lecture trouvée, à 5 % de fausses alertes sur les passants | 49 % | 68 % |
| Téléphone trouvé, à 5 % de fausses alertes sur les passants | 12 % | 23 % |
| Aux seuils du mode caméra (0,5 ; téléphone 0,75) : lecture trouvée / juste | 28 % / 87 % | 57 % / 73 % |
| Aux mêmes seuils : téléphone trouvé / juste | 3 % / 78 % | 25 % / 75 % |
| Aux mêmes seuils : fausses alertes, personnes actives / passants | 2 % / 2 % | 7 % / 9 % |

- **La lecture progresse nettement ; le téléphone double, mais trois sur quatre sont encore manqués.**
- Correction : une première version de cette mesure annonçait 15 % pour le téléphone et 65 % pour la lecture. Elle
  écartait trop d'exemples de l'apprentissage. La couche livrée, elle, n'a pas changé.
- Sans passants dans l'apprentissage, le modèle voyait des téléphones partout dans une foule (30 % des passants).
- Quatre fois plus d'exemples font passer le téléphone de 20 à 23 % seulement, et zoomer sur le haut du corps apporte
  1 à 4 points. MViT, figé et appris de près, semble être la limite : d'où l'entraînement complet ci-dessous.
- Première mesure, le 26/12, sur les 64 séquences d'exemple de MEVA (3 personnes par action) : lire 19/23,
  téléphoner 1/23, écran 0/20. La mesure ci-dessus la remplace.
- Manger, boire et fumer ne sont pas annotés dans MEVA : non mesurés sur caméra fixe.

### Premier entraînement complet sur carte graphique (27/12/2026, `scripts/train_gpu.py` au commit f9ec00d)
Tout MViT est réentraîné sur 3 535 extraits (caméras, passants, vidéos de près) ; 12 passages, 1 h 43 sur Kaggle.
Test sur 9 caméras **et** 2 jours jamais vus : 301 téléphones, 144 lectures, 126 passants, et les 410 vidéos de près.
Dès qu'un modèle réentraîné (65 Mo, absent du dépôt) est dans `models/`, l'application l'utilise dans les deux modes et
regarde le haut du corps des personnes debout. Sinon elle garde les couches décrites plus haut. Les actions
reconnues ne changent pas.

| Mêmes extraits de test, haut du corps pour le modèle réentraîné | Dernière couche seule | Réentraîné |
|---|---|---|
| Vidéos de près, bonnes réponses | 78,3 % | 80,2 % |
| Téléphone trouvé, à 2 / 5 / 10 % de fausses alertes sur les passants | 16 / 23 / 36 % | 46 / 73 / 76 % |
| Lecture trouvée, à 2 / 5 / 10 % de fausses alertes sur les passants | 53 / 79 / 87 % | 76 / 80 / 81 % |

Les seuils à 2, 5 et 10 % sont calés sur les passants du test (126 seulement) : ces lignes sont optimistes.
L'application garde plutôt les seuils fixés **avant** cet entraînement (0,5 ; téléphone 0,75). Avec eux :

| Mode caméra, position de la personne donnée | Résultat | Intervalle à 95 % |
|---|---|---|
| Téléphone trouvé / juste quand il est annoncé | 60 % / 87 % | 54-67 / 77-94 |
| Lecture trouvée / juste quand elle est annoncée | 51 % / 87 % | 34-66 / 80-94 |
| Fausses alertes, passants / autres activités | 6 % / 5 % | 2-11 / 2-9 |
| Lecteurs pris pour des gens au téléphone | 10 % | 3-18 |

Le choix « haut du corps » plutôt que « corps entier » (54 % de téléphones au même seuil) a été fait sur ce test.
De près, au seuil de 0,53, les fausses alertes sur « autre » restent à 19 % (9 % en mode strict).

### Chaîne complète, avec notre propre détection des personnes (27/12/2026)
44 vidéos de 6 s des mêmes caméras de test : 20 téléphones, 10 lectures, 14 scènes de passants. Petit échantillon.

| | Ancien détecteur | YOLOX-s | YOLOX-s et option « Foule » (`--foule`) |
|---|---|---|---|
| Personne annotée bien suivie (sur 30) | 23 | 27 | 27 |
| ... et jugée au moment annoté | 21 | 21 | 27 |
| Téléphone trouvé au moment annoté (sur 20) | 7 | 6 | 6 |
| Lecture trouvée au moment annoté (sur 10) | 1 | 1 | 5 |
| Passants avec au moins une fausse alerte | 5 sur 57 | 4 sur 61 | 9 sur 76 |
| Calcul par seconde de vidéo, foule / 5 personnes (4 cœurs) | 3,9 / 2,0 s | 3,2 / 1,6 s | 7,5 / 1,5 s |

- Le mode caméra utilise YOLOX-s (Megvii, licence Apache 2.0, 36 Mo téléchargés à la première utilisation) avec OpenCV.
  Choisi sur 147 images d'autres caméras et d'autres jours : 83 % des personnes trouvées contre 71 %, 4 fois plus vite.
- Dans une foule, la perte venait surtout des personnes pas encore examinées (4 par seconde). `--foule` examine tout le
  monde toutes les 2 s : utile pour la lecture, mais plus lent, et plus de personnes jugées donne plus de fausses alertes.
- Le téléphone ne progresse pas : la limite est maintenant la reconnaissance elle-même, pas le repérage.
- Agrandir les cadres du détecteur, plus étroits que les cadres annotés, n'apporte rien (140 extraits).

### Deuxième entraînement (27/12/2026)
Le premier apprenait ses exemples par cœur. Changements : 8 951 extraits au lieu de 3 535 (3 377 téléphones sur caméras au
lieu de 1 116), mélange d'extraits, cadrage du buste variable, moyenne glissante des poids ; 16 passages, 2 h 24.
Cadrage et seuil du téléphone (0,60) choisis sur 617 extraits **de réglage** : caméras de test, mais autres jours, et ces
heures sont retirées de l'apprentissage. Seuil de la lecture laissé à 0,5.
```
python scripts/kaggle_gpu.py envoyer      # demarre
python scripts/kaggle_gpu.py etat
python scripts/kaggle_gpu.py recuperer    # resultats et modele dans models/gpu2/
```
Les deux modèles sur les mêmes 1 531 extraits de test (9 caméras et 2 jours jamais vus, position donnée) :

| | Premier | Deuxième | Écart (intervalle à 95 %) |
|---|---|---|---|
| Téléphone trouvé / juste | 56 % / 87 % | 57 % / 86 % | +1 point (-6 à +7) |
| Lecture trouvée / juste | 53 % / 83 % | 68 % / 89 % | **+15 points (+5 à +25)** |
| Fausses alertes, passants et autres activités | 6 % | 7 % | +1 point (-1 à +3) |
| Vidéos de près, bonnes réponses | 80 % | 80 % | |

Chaîne complète avec `--foule`, 44 vidéos : téléphone 6 sur 20 (inchangé), lecture 4 sur 10 (5 avant), passants avec
une fausse alerte 11 sur 76 (9 avant). Pas de différence claire sur si peu de vidéos.

- L'application prend `models/gpu2/` s'il existe, sinon `models/gpu/`. Pour revenir au premier, renommer `models/gpu2`.
- **Trois fois plus d'exemples n'aident pas le téléphone.** La taille de la personne non plus : 51 % trouvés au-dessus de
  200 pixels, 57 à 72 % en dessous. Sur 24 téléphones manqués regardés un par un, environ la moitié montrent une personne
  de dos ou un téléphone caché : invisible depuis cette caméra, même pour un humain.
- Moyenne des poids des deux modèles : pas mieux. Moyenne de leurs réponses : 61 % de téléphones et un peu moins de
  fausses alertes, mais deux fois plus de calcul ; non gardé.

Si la file d'attente de Kaggle bloque : `python scripts/kaggle_gpu.py annuler`, puis `notebooks/entrainement_colab.ipynb`
dans Google Colab (version allégée ; garde son travail sur Google Drive et reprend après une coupure). Pas encore essayé
dans Colab même.

### Version automatique, sans réglage (29/12/2026)
Les options `--camera` et `--foule` des mesures ci-dessus n'existent plus. Mêmes 44 vidéos, même modèle, contre `--foule` :

| | Avant (`--foule`) | Automatique |
|---|---|---|
| Écart moyen sur le nombre de personnes, par vidéo | 6,2 | 2,9 |
| Personnes annotées trouvées (sur 260) | 200 | 188 |
| Téléphone trouvé au moment annoté (sur 20) | 6 | 9 |
| Lecture trouvée au moment annoté (sur 10) | 4 | 3 |
| Passants avec au moins une fausse alerte | 11 sur 76 | 5 sur 55 |
| Calcul total | 2 163 s | 1 597 s |

- Règles du suivi choisies sur 24 autres vidéos (écart de 6,1 à 2,0). L'écart compare aux personnes annotées dans MEVA ;
  certaines personnes réelles n'y sont pas annotées, le vrai écart est donc sans doute plus petit.
- Le prix à payer : une personne presque toujours mal visible n'est plus comptée ni jugée.
- De près (410 vidéos), YOLOX remplace l'ancien détecteur : 81 % de bonnes réponses contre 80 %. Avec les seuils,
  fausses alertes sur « autre » : 18 % contre 19 %. Dans 12 vidéos, aucune personne n'est trouvée.
- Les deux usages du téléphone comptent ensemble ; l'usage est précisé s'il est net (80 %), sinon « utiliser son téléphone ».

### Mieux trouver le téléphone, sans réentraîner (29/12/2026)
71 vidéos de 16 s : 26 de réglage (autres jours) et 45 de test (3 sans personne annotée jugée), toutes les personnes jugées.
Règle gardée (`phone_moments`) : une fois le seuil de 0,60 atteint, 0,30 suffit pour prolonger, avant et après.

| Test : 349 extraits au téléphone, 1 779 autres | Avant | Après | Écart (intervalle à 95 %) |
|---|---|---|---|
| Moments au téléphone trouvés | 52 % | 61 % | +8 points (+4 à +13) |
| Autres moments pris pour du téléphone | 8 % | 12 % | +5 points (+3 à +7) |
| Personnes signalées à tort (sur 251) | 33 | 33 | |
| Lecture trouvée (91 extraits) | 55 | 55 | |

- La règle prolonge des alertes ; elle n'en crée pas. Une personne jamais reconnue le reste.
- Une première règle, choisie sur le réglage (moyenne sur 6 s voisines), trouvait 62 % mais signalait 41 personnes à tort :
  refusée après le test. La règle gardée a donc été préférée en voyant le test : gain à prendre comme un peu optimiste.
- Les annotations oublient des téléphones : sur les 16 personnes « à tort » les plus sûres, au moins 4 en tiennent un.
  D'autres fument ou ont la main à la bouche : vraies erreurs.
- Essayé sans gain net : chercher l'objet téléphone avec YOLOX-s sur le buste agrandi (test : 56 à 57 %, à fausses alertes
  égales ; presque rien pour les appels), corps entier et buste ensemble, deux états avec transitions (HMM).

### Deuxième modèle, visage et mains en gros plan (entraîné le 30/12/2026, non activé)
Essai sans rien réapprendre : le modèle actuel regarde aussi un gros plan (`close_up`), et les deux avis sont réunis.
Téléphones trouvés à 5 % de fausses alertes, sur les extraits au téléphone : réglage 42 → 49 %, test 56 → 64 %.
Mais la lecture baisse aux seuils choisis (test : 68 → 55 %) et le calcul double : non activé dans l'application.
D'où un deuxième modèle entraîné sur ce gros plan, avec la même séparation apprentissage / réglage / test :
```
python scripts/kaggle_gpu.py envoyer gros-plan      # puis etat, et recuperer : models/gros_plan/
```
Il est mesuré seul, puis réuni au premier (relu sur Kaggle dans le carnet `gesture-coach-actions-2`).
Les commandes `kaggle_gpu.py` des sections précédentes concernaient le premier modèle.

Résultat sur les 1 531 extraits de test : téléphone trouvé 57 → 63 %, fausses alertes 7 → 5 %, mais lecture 68 → 60 %.
Le gros plan ne donnera donc son avis que sur le téléphone (`add_close`). Mesure sur 71 vidéos entières, avec le code de
l'application, avant de l'activer :
```
python scripts/kaggle_gpu.py envoyer mesure      # puis etat mesure, et recuperer mesure
```

Première mesure (45 vidéos de test, seuil 0,50 pour les deux modèles) : moments au téléphone 61 → 72 % (+5 à +18), mais
moments pris à tort pour du téléphone 12 → 16 % (+1 à +6). Lecture inchangée (55 sur 91). **Non activé** : le premier
modèle seul, avec un seuil plus bas, trouverait déjà environ 68 % au même niveau de fausses alertes (calcul refait à part).
Les lignes « personnes » de cette mesure étaient fausses (elles comptaient des vidéos) ; corrigé.
Deuxième mesure : le seuil est choisi sur le réglage pour ne pas dépasser les fausses alertes actuelles, puis vérifié sur
le test. Le gros plan n'est plus calculé qu'à partir de 0,10 de doute (40 % des extraits), sans perte sur les extraits.

**Verdict (30/12/2026) : non activé, gain non confirmé.** Seuil des deux modèles choisi sur le réglage : 0,60.

| Test, 45 vidéos entières | Actuel | Les deux modèles | Écart (intervalle à 95 %) |
|---|---|---|---|
| Moments au téléphone trouvés | 61 % (210/342) | 65 % (223/342) | -1 à +11 points |
| Autres moments pris pour du téléphone | 12 % | 12 % | -3 à +2 |
| Personnes au téléphone vues | 46 sur 78 | 49 sur 78 | -2 à +11 |
| Personnes signalées à tort | 31 sur 246 | 29 sur 246 | -3 à +2 |
| Moments de lecture trouvés | 55 sur 91 | 56 sur 91 | 0 à +4 |

Sur le réglage : 49 → 52 % (-5 à +14). Pour l'essayer quand même : `ActionModel(close=CLOSE_FILE)`.
Seuil plus sévère du modèle actuel, 0,80 au lieu de 0,60 : personnes signalées à tort 14 → 9 sur 143 au réglage
(31 → 14 sur 246 au test), mais téléphone trouvé 49 → 33 % (61 → 52 %). Non changé.

### Journal d'alertes (30/12/2026)
`src/alertes.py` : `journal(res, video)` liste les actions qui durent, avec heure, personne, action, durée et image.
Deux niveaux : « alerte » à partir de 6 s reconnues, « a_verifier » en dessous (visible, mais pas une alerte).
Une hésitation de 2 s au plus ne coupe pas l'action. Les images restent en mémoire : rien n'est écrit sur le disque.

6 s choisi sur les 26 vidéos de réglage : la plus longue durée qui n'y perd pas plus d'une personne au téléphone (12 → 11).
Une alerte est juste si l'action annoncée est annotée pendant ce temps, pour cette personne :

| 42 vidéos de test de 16 s | Toutes les durées | 6 s et plus | 10 s et plus |
|---|---|---|---|
| Alertes justes / fausses | 59 / 65 | 45 / 31 | 33 / 15 |
| Personnes au téléphone vues (sur 78) | 48 | 37 | 26 |
| Personnes signalées à tort pour le téléphone (sur 251) | 33 | 22 | 12 |

- Deux fois moins de fausses alertes, mais une personne au téléphone vue sur quatre passe en « à vérifier ».
- Encore 4 alertes sur 10 sont fausses selon les annotations, qui oublient certains téléphones : à vérifier à l'œil.
- Vidéos de 16 s seulement : le nombre de fausses alertes par heure de caméra n'est pas mesuré.

### Où le modèle se trompe, et troisième entraînement (30/12/2026)
Les 150 extraits de réglage (sur 253) où le téléphone est manqué au seuil 0,60, classés à l'œil sur une image chacun :
environ 72 où le geste ou le téléphone se voit (48 %), 29 douteux, 49 cachés ou de dos (33 %). Beaucoup viennent des mêmes
personnes dans deux caméras (foule à contre-jour, couloir). Classement approximatif, fait par une seule personne (Claude).
Sur 19 extraits « autre » notés 0,4 ou plus : 4 cadres sans personne au centre et 3 ou 4 vrais téléphones oubliés par
les annotations.

De près, les confusions sont réparties (le plus : « téléphoner » pris pour « manger », 6 sur 45). Le modèle n'a vu que
878 vidéos de près, dont environ 200 de téléphone, et « boire » seulement avec de l'alcool.

D'où `train_gpu.py --plus` : jusqu'à 8 790 vidéos de Kinetics-600 en plus (61 classes : tasses, pipe, et surtout des
gestes qui ressemblent : maquillage, flûte, télécommande, cartes...), trois cadrages mélangés, un réglage de près
(vidéos jamais vues) et 40 tasses de test. Les vidéos de test restent les mêmes et sont retirées de l'apprentissage.
```
python scripts/kaggle_gpu.py envoyer modele3      # puis etat modele3, et recuperer modele3
```
Le même calcul mesure ensuite ce modèle contre l'actuel sur les 71 vidéos entières. Il n'est pas activé d'office.

Objectif : de près, 80 → 88 % ; caméras, téléphones trouvés 61 → 70 % des moments sans plus de fausses alertes.
Hors d'atteinte : les téléphones cachés ou de dos, environ un cinquième des extraits de réglage. 100 % n'existe pas.

Résultats (31/12/2026), sur les vidéos de test :

| | Actuel | Troisième modèle, image large |
|---|---|---|
| De près, bonne réponse | 80 % | 84 % |
| Tasses (café, thé) reconnues | non mesuré | 92 % |
| Caméras : moments de lecture trouvés | 55 / 91 | 71 / 91 (écart +1 à +34 points) |
| Caméras : moments au téléphone trouvés / autres pris à tort | 61 % / 12 % | 50 % / 8 % |
| Les mêmes, à fausses alertes égales | 61 % / 12 % | 62 % / 12 % |

Mieux de près et en lecture, pas mieux pour le téléphone sur caméra. Mais sur les extraits, ce modèle trouve bien mieux
le téléphone quand il regarde le visage et les mains (62 % contre 50 % en image large, à 5 % de fausses alertes ; même
sens sur le réglage : 49 % contre 30 %).

### Combiner image large et gros plan (31/12/2026, activé)
`scripts/choisir_recette.py` compare 9 façons de réunir les modèles et les cadrages sur les 71 vidéos entières. La façon
et le seuil sont choisis sur le réglage seulement, avec des règles écrites avant la mesure ; le test sert une fois.
```
python scripts/kaggle_gpu.py envoyer recette      # puis etat recette, et recuperer recette
```
Choisi : le troisième modèle juge tout en image large ; pour le téléphone, il se réunit en gros plan avec le deuxième
modèle (visage et mains), seuil 0,58.

| | Réglage (26 vidéos) | Test (45 vidéos) | Écart sur le test, à 95 % |
|---|---|---|---|
| Moments au téléphone trouvés | 49 → 69 % | 61 → 64 % | -5 à +14 |
| Autres moments pris pour du téléphone | 8 → 8 % | 12 → 13 % | -3 à +4 |
| Moments de lecture trouvés | 12/14 → 4/14 (une seule vidéo ou presque) | 55/91 → 72/91 | **+1 à +37** |
| Personnes signalées à tort (téléphone) | 10 → 10 % | 13 → 13 % | -3 à +3 |
| De près, bonne réponse (extraits) | | 80 → 82 % | |

- **Le gain sur le téléphone n'est pas confirmé** : le grand progrès du réglage est surtout dû au choix fait dessus.
- Activé pour la lecture et les vidéos de près. L'application le prend si `models/gpu3/mvit_actions.pt` et
  `models/gros_plan/mvit_gros_plan.pt` existent. Pour revenir en arrière, renommer `models/gpu3`.
- Mêmes réponses que la mesure (écart < 0,000001 sur une vidéo), mais 2,3 fois plus lent : 71 s au lieu de 31 s pour
  12 s de vidéo à 3 personnes (4 cœurs).
- Pour aller plus vite, pas de gros plan quand l'image large donne moins de 5 % au téléphone (choisi sur le réglage :
  68,7 → 68,0 % trouvés). Test : 64,0 % trouvés, inchangé, autres moments pris à tort 12,6 → 11,8 %, 29 % de gros plans en moins.
- Lecture perdue sur le réglage : les 14 moments sont une seule personne, dans une seule vidéo ; l'image large seule en
  trouvait 14. La perte vient donc des avis en gros plan, qui ne servent qu'au téléphone mais font baisser le reste.
  Le gros plan coupe le livre posé sur les genoux. Avec la règle des 5 % : 10 sur 14 au lieu de 4.
- Écarté : laisser le dernier mot à l'image large quand elle est sûre d'une lecture (0,5 ou plus). Réglage 13/14, mais sur le
  test aucun gain en lecture (72 → 71 sur 91) et moins de téléphones trouvés (64,0 → 60,8 %).
- Le journal d'alertes (6 s) a été réglé et mesuré avec l'ancien modèle : à remesurer.

### Un gros modèle « professeur » pour le téléphone (mesuré le 01/01/2027)
V-JEPA 2 ViT-L (Meta, licence MIT, 300 millions de paramètres), dans sa version déjà entraînée sur les gestes avec objets de
Something-Something v2 : https://huggingface.co/docs/transformers/model_doc/vjepa2. Trop lent pour un PC sans carte graphique : il
servirait à instruire un petit modèle, de même taille que l'actuel. `train_gpu.py --plus --professeur` l'entraîne (8 dernières
couches sur 24) sur les mêmes extraits, puis `choisir_recette.py --professeur` le compare à l'application.
```
python scripts/kaggle_gpu.py envoyer professeur      # puis etat professeur, et recuperer professeur
```
Règle fixée avant la mesure : on continue s'il gagne au moins 5 points de note (téléphone) sur les extraits de réglage.

Résultats, sur les mêmes extraits. Note : téléphones trouvés, en moyenne à 4-10 % de fausses alertes.

| | Application | Professeur, buste |
|---|---|---|
| Téléphone, note, réglage | 49,8 | 69,3 |
| Téléphone, note, test | 65,2 | 75,6 |
| De près, bonne réponse, test | 82 % | 87 % |
| Lecture trouvée / juste, caméras de test | 81 % / 94 % | 62 % / 96 % |

Il voit nettement mieux le téléphone et les vidéos de près. Il annonce moins souvent la lecture, au même seuil de 0,5.

### Le professeur instruit le petit modèle (01/01/2027, non gardé)
`train_gpu.py --eleve` : le petit modèle part du troisième et apprend à donner les réponses du professeur sur les mêmes images,
mélangées deux à deux au hasard, et sur des passants des caméras d'apprentissage que personne n'a annotés. Le même calcul
compare ensuite l'élève, seul ou avec plusieurs cadrages, à l'application, sur les 71 vidéos entières. Le choix se fait
sur le réglage ; à moins de 2 points de la meilleure note, la façon la plus rapide est gardée.
```
python scripts/kaggle_gpu.py envoyer eleve      # puis etat eleve, et recuperer eleve
```
Résultat : **l'élève ne fait pas mieux que l'application** (note sur le réglage 45,6 au mieux contre 50,8), donc il n'est pas activé.
Seul, il est plus rapide, et de près il fait 83 à 84 %, comme le troisième modèle. Entraînement arrêté par le temps au passage 16
sur 24 ; l'erreur ne baissait presque plus. Le petit modèle semble trop limité pour retenir ce que voit le professeur
(même cadrage buste, téléphone trouvé à 5 % de fausses alertes sur les passants du test : 64 % contre 79 %).

### Petit et gros modèle ensemble (préparé le 01/01/2027, pas encore mesuré)
Le petit modèle regarde tout le monde, et le professeur n'est appelé que dans le doute. Vitesse sur 4 cœurs, par extrait : petit
modèle 0,65 s, professeur 3,6 s, ou 2,2 s allégé (calculs sur 8 bits). L'application fait aujourd'hui environ 2,4 avis du petit
modèle par extrait. Il faut donc moins de la moitié des extraits au professeur pour garder à peu près la même vitesse.
`scripts/choisir_professeur.py` choisit sur le réglage quand l'appeler, puis mesure sur les 71 vidéos entières et les vidéos de
près, et vérifie que la version allégée donne les mêmes réponses. Ses règles sont écrites en tête du fichier.
```
python scripts/kaggle_gpu.py envoyer duo      # puis etat duo, et recuperer duo
```

## Limites
- **Pas prêt pour une vraie surveillance** : sur vidéo complète, environ un téléphone sur deux est encore manqué.
- Les fausses alertes sont comptées par extrait de 2 s : sur une caméra qui tourne en continu, elles s'accumulent.
- « Boire » : café et thé reconnus à 92 % de près avec le troisième modèle ; l'eau reste à vérifier.
- Quand on mange et boit à la même table, les deux se confondent.
- Au-delà de 4 personnes, elles sont jugées à tour de rôle, toutes les 2 s : une action courte peut être manquée.
- Le nombre de personnes peut se tromper d'une ou deux, surtout en foule : quelqu'un compté deux fois (caché puis revenu,
  manteau posé à côté) ou deux personnes aux vêtements proches réunies sous le même numéro.

## Droits et vie privée
- Aucune identification : pas de reconnaissance de visage, les numéros ne valent que pour la vidéo en cours.
- Filmer et analyser des personnes est encadré par le RGPD. Pour l'espace public en France, la CNIL considère que
  la loi n'autorise pas la police et les collectivités à brancher des outils de détection de comportements
  sur la vidéoprotection, sauf texte spécifique :
  https://www.cnil.fr/fr/cameras-dites-augmentees-dans-les-espaces-publics-la-position-de-la-cnil
- Les vidéos Kinetics viennent de YouTube et appartiennent à leurs auteurs : usage d'essai et de recherche, ne pas
  les republier. Vérifier les droits des poids préentraînés avant tout usage commercial.

## Ajouter une action
Ajouter ses classes Kinetics-600 dans `SOURCES` (scripts/train_actions.py) et son nom dans `ACTIONS`
(src/actions.py), puis `--telecharger --extraire --apprendre`.

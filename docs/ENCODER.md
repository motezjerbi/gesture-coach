# Phase 3 : encodeur de gestes appris

## Idée
Au lieu de juger le geste sur des angles choisis à la main, on **apprend** une représentation
du geste à partir de beaucoup de vidéos, **sans étiquettes** (ni nom de signe, ni note de qualité).

- **Entrée** (à chaque image) : les angles de la main (`src/features.py`) + l'emplacement du
  poignet par rapport aux épaules. Ils sont déjà insensibles à la caméra penchée et à la taille.
- **Modèle** (`src/encoder.py`) : Transformer temporel (3 couches, 4 têtes, dimension 64,
  ~100 000 paramètres) : un vecteur par image, qui tient compte de ce qui se passe avant et après.
- **Pré-entraînement auto-supervisé** :
  1. *reconstruction masquée* : 25 % des images sont cachées, le modèle doit les retrouver ;
     il apprend la dynamique normale d'un geste ;
  2. *invariance aux nuisances* (contrastif InfoNCE) : deux versions du même geste (vitesse
     ×0,7 à ×1,4, jusqu'à 20 % d'images perdues, bruit capteur, caméra penchée) doivent avoir le
     même résumé, deux gestes différents des résumés différents.
  Les **fautes** du banc d'essai ne sont **jamais** utilisées à l'entraînement : sinon le banc ne
  prouverait plus rien.
- **Scoreur hybride** (`EncoderScorer`) : la *forme* (et la faute locale) est jugée dans la zone
  normale des vecteurs appris ; le *rythme*, la *complétude* et l'*amplitude* restent mesurés sur
  les angles. Raison mesurée : avec la forme seule dans l'espace appris, l'hésitation passait de
  9/10 à 0/10 signes OK (l'encodeur apprend à ignorer la vitesse, donc les arrêts).

## Protocole de validation
L'encodeur est entraîné sur des signes **différents** de ceux du banc d'essai. On mesure ainsi
s'il a appris quelque chose de général sur les gestes de la main, pas par cœur des signes précis.

## Premier essai (petit, côté Claude, CPU 4 cœurs)
Entraîné sur 10 signes (560 gestes, 30 époques, 3 min 30), testé sur 10 autres signes jamais vus.

| faute (signes OK / 10) | v2 (angles) | encodeur hybride |
|---|---|---|
| flexion index / majeur / pouce | 1 / 2 / 6 | 0 / 0 / 4 |
| rotation main | 4 | 3 |
| tremblement | 3 | 0 |
| geste trop petit | 2 | 3 |
| hésitation | 9 | 9 |
| inachevé | 0 | 0 |
| nuisances (vitesse / images perdues / bruit) | 7 / 8 / 10 | 7 / 8 / 10 |

**Lecture** : avec 560 gestes, l'encodeur est moins bon que la v2 sur la forme. C'est attendu :
c'est environ 50 fois moins que les données disponibles. Le test qui compte est l'entraînement sur
l'archive complète (80 signes, ~25 000 gestes), puis le banc sur les 20 signes jamais vus.

## Entraînement complet (machine de Lolo, CPU)
Voir le README (« Phase 3 »). Durée estimée : 1 à 2 h pour 15 époques sur ~25 000 gestes.

## Entraînement complet (machine de Lolo, CPU, 62 min)
L'archive contient en fait **80 signes** (31 724 vidéos). Pré-entraînement sur les **60 signes hors
banc** (21 371 gestes, 15 époques) ; banc sur les **20 signes jamais vus** par l'encodeur.
Pertes finales : reconstruction 0,151, contrastif 0,033 (la courbe est plate dès l'époque 12).

| signes OK / 20 | v2 (angles) | encodeur v3 (hybride) |
|---|---|---|
| flexion index | 4 | 2 |
| flexion majeur | 5 | 1 |
| flexion pouce | 15 | 15 |
| rotation main | 11 | **14** |
| tremblement | 5 | 3 |
| geste trop petit | 3 | 4 |
| hésitation | 18 | 18 |
| inachevé | 0 | 0 |
| vitesse / images perdues / bruit (nuisances) | 13 / 17 / 16 | 14 / 16 / 17 |
| échelle / caméra penchée | 20 / 20 | 20 / 20 |

**Lecture.**
- L'encodeur **généralise** à des signes jamais vus : il fait jeu égal avec la v2 sur la plupart des
  lignes, et **mieux sur l'orientation de la main** (14 contre 11).
- Il est **moins fin sur les doigts** (index, majeur) et le tremblement : ses objectifs
  d'entraînement (retrouver des images cachées, reconnaître un même geste sous des nuisances)
  ne l'obligent pas à séparer finement la position de chaque doigt.
- Aucun des deux ne voit le geste inachevé.
- Les deux approches ont des **forces complémentaires** → prochaine étape naturelle : les combiner
  (ensemble), ce qui était aussi prévu pour la fiabilité.
- Limite du banc : 5 gestes de test par signe, donc un écart de 1 à 3 signes peut être du bruit.
  Il faut des intervalles de confiance.

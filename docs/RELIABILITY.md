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

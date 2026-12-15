# Banc de dégradations contrôlées

## Pourquoi
Un score « /100 » n'a de valeur que si on peut **prouver** qu'il mesure la qualité du geste.
Sans note humaine d'expert, on fabrique la vérité : on part d'un bon geste et on l'abîme
d'une quantité **connue**. On sait donc dans quel ordre les versions doivent être classées.

## Les dégradations (`src/degradations.py`)

**Fautes** : le score doit baisser, et d'autant plus que la faute est grande.

| nom | ce qu'on fait | sévérités |
|---|---|---|
| flexion_index / majeur / pouce | plie un doigt de X° (os de même longueur) | 0 → 60° |
| rotation_main | main tournée autour de l'axe vertical | 0 → 60° |
| tremblement | oscillation lente de la main | 0 → 0,2 taille de main |
| geste_trop_petit | mouvement réduit vers la pose moyenne | 0 → 80 % |
| hesitation | le geste se fige au milieu | 0 → 80 % de la durée |
| inacheve | la fin du geste manque | 0 → 50 % |

**Nuisances** : ce n'est pas une faute, le score doit rester stable.

| nom | ce qu'on fait | sévérités |
|---|---|---|
| vitesse | geste plus lent ou plus rapide | ×0,5 → ×2 |
| echelle | main plus grande ou plus petite | ×0,7 → ×1,5 |
| camera_penchee | caméra tournée dans le plan de l'image | 0 → 30° |
| images_perdues | le détecteur rate des images | 0 → 50 % |
| bruit_capteur | bruit sur chaque point | 0 → 0,02 |

## Les mesures (`src/benchmark.py`)
- **spearman** (fautes) : la sévérité et la « badness » sont-elles dans le même ordre ? 1 = parfait.
- **monotonie** (fautes) : part des paliers où le score se dégrade bien.
- **effet** (fautes) : de combien la faute maximale éloigne le geste, en écarts-types de la population
  de référence. Au-dessus de 1, la faute est clairement visible.
- **dérive** (nuisances) : le plus grand écart provoqué par la nuisance, même unité. Idéal 0, au-dessus de 0,5 le score est trompé.
- Verdict : faute **OK** si spearman > 0,9 et effet > 1 ; nuisance **OK** si dérive < 0,5.

## Protocole (`scripts/run_benchmark.py`)
1. Les N gestes les plus proches de la norme (5 par défaut) servent de **gestes de test**.
2. Ils sont **retirés** des références (sinon le modèle se reconnaîtrait lui-même).
3. Chaque scoreur est construit sur les références, puis évalué sur les gestes de test abîmés.

```
python scripts/run_benchmark.py              # signe bye
python scripts/run_benchmark.py --synthetic  # sans données, gestes synthétiques
```

## Premiers résultats : gestes synthétiques (contrôle du code, pas une conclusion)
30 mains synthétiques qui font « au revoir » (`src/synthetic.py`), 5 de test.

| défaut trouvé | expert unique (DTW) | 5 voisins (DTW) |
|---|---|---|
| flexion des doigts | détectée, mais effet faible (0,6 à 0,9 σ) | mieux (1 à 1,25 σ) |
| **hésitation** | **le score s'améliore** quand on hésite (spearman −0,6) | idem (−0,9) |
| **geste inachevé** | mal détecté (spearman 0,5) | idem |
| geste trop petit | effet très faible (0,2 σ) | échec |
| **caméra penchée de 30°** | le score s'effondre (−97 points) | idem |
| vitesse, échelle, images perdues, bruit | stable | stable |

Ce que ça nous apprend sur la méthode actuelle :
1. **DTW efface le temps** : il « absorbe » les arrêts et les morceaux manquants. Le modèle doit
   aussi juger le **rythme** et la **complétude**, pas seulement la forme.
2. **Pas d'invariance à la caméra** : une caméra penchée est confondue avec une vraie faute
   d'orientation. Il faut séparer « orientation de la caméra » et « orientation de la main ».
3. Plusieurs références (k voisins) rendent le score plus sensible aux vraies fautes :
   c'est le premier signe que l'idée du « manifold expert » est la bonne.

Ces conclusions doivent être confirmées sur les **vraies données** (`bye`, puis d'autres signes).

## Résultats sur les vraies données : signe `bye` (40 gestes, 5 de test, 35 de référence)

| dégradation | expert unique | 5 voisins |
|---|---|---|
| flexion index (60°) | ÉCHEC (spearman −0,18, effet 0,00 σ) | faible (0,87 ; 0,10 σ) |
| flexion majeur (60°) | ÉCHEC (0,25 ; 0,04 σ) | faible (0,95 ; 0,10 σ) |
| flexion pouce (60°) | faible (1,00 ; 0,35 σ) | faible (1,00 ; 0,37 σ) |
| rotation de la main | OK (3,15 σ, −82 points) | OK (2,42 σ, −60 points) |
| tremblement | faible (0,08 σ) | faible (0,11 σ) |
| geste trop petit | ÉCHEC | ÉCHEC (le score **monte** : spearman −1) |
| hésitation | ÉCHEC | ÉCHEC (le score monte) |
| geste inachevé | ÉCHEC | ÉCHEC |
| caméra penchée 30° | ÉCHEC (−19 points) | ÉCHEC (−44 points) |
| vitesse, échelle, images perdues, bruit | OK | OK |

**Lecture.** Sur de vraies personnes, les écarts naturels entre signeurs sont grands, et la distance
actuelle est dominée par **l'orientation de la main**. Résultat : un doigt plié de 60° ne pèse presque
rien (0,1 σ), alors qu'une caméra penchée fait chuter le score. Le score actuel mesure surtout
« la main est-elle tournée comme l'expert », pas « le geste est-il bien fait ».

**Trois causes identifiées, donc trois corrections pour le scoreur v2 :**
1. *Distance diluée* : un doigt = 3 points sur 21, moyennés avec tout le reste. → Décrire la main par ses
   **angles d'articulation** (insensibles à la rotation et à la caméra, très sensibles à la flexion).
2. *Pas de notion de variabilité normale* : toutes les articulations comptent pareil, alors que certaines
   varient beaucoup entre signeurs et d'autres très peu. → Normaliser chaque articulation et chaque instant
   par la variabilité des références (premier vrai « manifold expert »).
3. *Le temps est effacé* par la DTW. → Mesurer à part le **rythme** (pentes du chemin DTW), la
   **complétude** (le geste couvre-t-il tout le prototype ?) et l'**amplitude** du mouvement.

## Scoreur v2 : « zone normale » (`src/features.py`, `src/manifold.py`)

Il applique les trois corrections ci-dessus :
1. **Angles** (21 par image) : 15 flexions signées (autour de l'axe latéral de chaque articulation, donc
   sans mélange avec l'écartement), 4 écartements mesurés dans le plan de la paume, 2 inclinaisons
   vers la caméra. Ils sont insensibles à la taille de la main et à une caméra penchée (testé).
2. **Bande normale** : un prototype construit par moyenne alignée de toutes les références (DBA),
   puis, à chaque instant et pour chaque angle, la moyenne et l'écart-type des signeurs. La forme d'un
   geste est jugée en nombre d'écarts-types (DTW « Mahalanobis »).
3. **Quatre composantes**, chacune comparée aux références jugées en *leave-one-out* :
   forme, rythme (plus long arrêt au milieu du geste, relatif à sa propre vitesse),
   complétude (DTW à fin libre, dans les deux sens du temps) et amplitude.
   La note combine les quatre ; `explain()` donne l'angle fautif, la phase et le sens.

### Résultats synthétiques (les 3 scoreurs)
| scoreur | degradation | type | spearman | monotonie | effet (σ) | chute /100 | derive (σ) | derive /100 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| expert_unique_dtw | flexion_index | faute | 0.98 | 0.92 | 0.59 | 9.83 |  |  | faible |
| expert_unique_dtw | flexion_majeur | faute | 1.00 | 1.00 | 0.78 | 15.12 |  |  | faible |
| expert_unique_dtw | flexion_pouce | faute | 1.00 | 1.00 | 0.73 | 13.55 |  |  | faible |
| expert_unique_dtw | rotation_main | faute | 1.00 | 1.00 | 3.75 | 97.68 |  |  | OK |
| expert_unique_dtw | tremblement | faute | 1.00 | 1.00 | 0.50 | 7.17 |  |  | faible |
| expert_unique_dtw | geste_trop_petit | faute | 0.86 | 0.80 | 0.27 | 1.83 |  |  | faible |
| expert_unique_dtw | hesitation | faute | 0.04 | 0.52 | -0.02 | 0.00 |  |  | ECHEC |
| expert_unique_dtw | inacheve | faute | 0.92 | 0.72 | 0.21 | 0.92 |  |  | faible |
| expert_unique_dtw | vitesse | nuisance |  |  |  |  | 0.04 | 0.00 | OK |
| expert_unique_dtw | echelle | nuisance |  |  |  |  | 0.00 | 0.00 | OK |
| expert_unique_dtw | camera_penchee | nuisance |  |  |  |  | 7.00 | 100.00 | ECHEC |
| expert_unique_dtw | images_perdues | nuisance |  |  |  |  | 0.03 | 0.00 | OK |
| expert_unique_dtw | bruit_capteur | nuisance |  |  |  |  | 0.11 | 0.37 | OK |
| k_voisins_dtw | flexion_index | faute | 0.98 | 0.92 | 0.99 | 22.91 |  |  | faible |
| k_voisins_dtw | flexion_majeur | faute | 1.00 | 1.00 | 1.23 | 28.55 |  |  | OK |
| k_voisins_dtw | flexion_pouce | faute | 0.99 | 0.96 | 1.16 | 26.77 |  |  | OK |
| k_voisins_dtw | rotation_main | faute | 1.00 | 1.00 | 5.91 | 98.68 |  |  | OK |
| k_voisins_dtw | tremblement | faute | 1.00 | 1.00 | 0.80 | 18.44 |  |  | faible |
| k_voisins_dtw | geste_trop_petit | faute | 0.89 | 0.84 | 0.36 | 8.03 |  |  | faible |
| k_voisins_dtw | hesitation | faute | -0.53 | 0.28 | -0.02 | -0.61 |  |  | ECHEC |
| k_voisins_dtw | inacheve | faute | 0.84 | 0.76 | 0.30 | 6.65 |  |  | faible |
| k_voisins_dtw | vitesse | nuisance |  |  |  |  | 0.05 | 1.00 | OK |
| k_voisins_dtw | echelle | nuisance |  |  |  |  | 0.00 | 0.00 | OK |
| k_voisins_dtw | camera_penchee | nuisance |  |  |  |  | 8.19 | 98.68 | ECHEC |
| k_voisins_dtw | images_perdues | nuisance |  |  |  |  | 0.05 | 0.62 | OK |
| k_voisins_dtw | bruit_capteur | nuisance |  |  |  |  | 0.20 | 4.14 | OK |
| zone_normale_v2 | flexion_index | faute | 0.87 | 0.80 | 0.86 | 24.95 |  |  | faible |
| zone_normale_v2 | flexion_majeur | faute | 0.99 | 0.96 | 1.73 | 50.09 |  |  | OK |
| zone_normale_v2 | flexion_pouce | faute | 1.00 | 1.00 | 1.10 | 31.76 |  |  | OK |
| zone_normale_v2 | rotation_main | faute | 0.94 | 0.80 | 5.46 | 83.11 |  |  | OK |
| zone_normale_v2 | tremblement | faute | 0.98 | 0.92 | 17.59 | 83.11 |  |  | OK |
| zone_normale_v2 | geste_trop_petit | faute | 1.00 | 1.00 | 12.60 | 83.11 |  |  | OK |
| zone_normale_v2 | hesitation | faute | 1.00 | 1.00 | 14.54 | 83.11 |  |  | OK |
| zone_normale_v2 | inacheve | faute | 1.00 | 1.00 | 25.84 | 83.11 |  |  | OK |
| zone_normale_v2 | vitesse | nuisance |  |  |  |  | 0.64 | 18.63 | limite |
| zone_normale_v2 | echelle | nuisance |  |  |  |  | 0.00 | 0.00 | OK |
| zone_normale_v2 | camera_penchee | nuisance |  |  |  |  | 0.00 | 0.00 | OK |
| zone_normale_v2 | images_perdues | nuisance |  |  |  |  | 0.51 | 14.62 | limite |
| zone_normale_v2 | bruit_capteur | nuisance |  |  |  |  | 4.20 | 83.11 | ECHEC |


Sur synthétique, la v2 détecte les **8 fautes** (dont hésitation, geste inachevé et geste trop petit,
que la DTW ratait) et elle est **parfaitement insensible à la caméra penchée et à la taille**.
Points faibles restants : le **bruit capteur** (les angles amplifient le bruit, et les références
synthétiques sont presque sans bruit, ce qui exagère sûrement le problème) ; la vitesse et les images
perdues sont « limite ». Verdict final à lire sur les vraies données.

### Résultats sur les vraies données `bye` (v2)

| dégradation | expert unique | 5 voisins | **v2 zone normale** |
|---|---|---|---|
| flexion index | ÉCHEC | faible (0,09 σ) | **OK** (spearman 0,99 ; 1,19 σ ; −34 pts) |
| flexion majeur | ÉCHEC | faible (0,10 σ) | **OK** (0,99 ; 1,12 σ ; −32 pts) |
| flexion pouce | faible | faible | **OK** (0,99 ; 2,72 σ ; −78 pts) |
| rotation main | OK | OK | faible (0,85 ; 0,78 σ) |
| tremblement | faible | faible | **OK** (0,93 ; 2,53 σ) |
| geste trop petit | ÉCHEC | ÉCHEC | faible (0,77 ; 1,72 σ) |
| hésitation | ÉCHEC | ÉCHEC | **OK** (1,00 ; 7,68 σ) |
| inachevé | ÉCHEC | ÉCHEC | ÉCHEC (−0,12) |
| caméra penchée | ÉCHEC (−19 pts) | ÉCHEC (−44 pts) | **OK (0 pt)** |
| vitesse / échelle / images perdues | OK | OK | OK (≤ 9 pts) |
| bruit capteur | OK | OK | limite (−23 pts) |

**Bilan :** 5 fautes sur 8 passent de « échec/faible » à OK, et la caméra n'a plus d'effet.
Restent : (1) *geste inachevé* : « bye » est une main qui s'agite plusieurs fois ; couper la fin
donne juste moins d'allers-retours, ce que font aussi certains natifs. Ce n'est pas mesurable sur un
signe répétitif : il faut des signes non répétitifs (phase 2). (2) *orientation* : seulement 2 angles
d'inclinaison, et les natifs varient beaucoup sur ce point. (3) *bruit capteur* : à traiter par un
meilleur lissage ou par l'encodeur appris.

**Découverte sur les données :** la séquence `4718_1124952146`, classée « pire signeur » depuis le
début, ne contient que **5 images** : c'est une détection ratée, pas un débutant. D'où le garde-fou
`can_judge()` : sous 30 % de la durée médiane (ou 10 images), le coach refuse de noter.

## Phase 2 : banc sur 20 signes (1 124 gestes, ~20 personnes par signe)

Commande : `python scripts/run_benchmark.py --signs <20 signes> --scorers expert,v2`.
« signes OK » = nombre de signes (sur 20) où le verdict est OK (faute : spearman > 0,9 et effet > 1 σ ;
nuisance : dérive < 0,5 σ).

| dégradation | type | expert unique : spearman / effet / OK | v2 : spearman / effet / chute /100 / OK |
|---|---|---|---|
| flexion index | faute | 0,32 / 0,05 σ / 0 | 0,82 / 0,88 σ / −17 / 7 |
| flexion majeur | faute | 0,39 / 0,07 σ / 0 | 0,68 / 0,93 σ / −18 / 5 |
| flexion pouce | faute | 0,61 / 0,16 σ / 0 | 0,96 / 1,19 σ / −23 / 11 |
| rotation main | faute | 0,96 / 2,77 σ / 17 | 0,48 / 0,32 σ / −6 / 1 |
| tremblement | faute | 0,80 / 0,07 σ / 0 | 0,70 / 1,54 σ / −30 / 6 |
| geste trop petit | faute | −0,47 / −0,09 σ / 0 | 0,79 / 2,74 σ / −50 / 7 |
| hésitation | faute | −0,37 / −0,09 σ / 0 | 0,99 / 7,92 σ / −91 / **20** |
| inachevé | faute | −0,02 / 0,07 σ / 0 | 0,26 / 0,28 σ / −5 / 0 |
| vitesse | nuisance | dérive 3,6 pts / 20 | 5,7 pts / 17 |
| échelle | nuisance | 0 / 20 | 0 / 20 |
| caméra penchée | nuisance | 27,6 pts / **1** | **0 / 20** |
| images perdues | nuisance | 2,6 pts / 20 | 6,5 pts / 16 |
| bruit capteur | nuisance | 0,4 pt / 20 | 7,0 pts / 15 |

**Lecture.**
- La v2 généralise : sur 20 signes, elle voit les fautes que l'ancien score ne voit **jamais**
  (flexions, tremblement, geste trop petit, hésitation : 0/20 avec l'expert unique), et la caméra
  penchée ne la trompe plus (20/20 contre 1/20).
- Mais beaucoup de verdicts restent « faibles » : un doigt plié de 60° éloigne le geste de ~0,9 σ
  seulement, c'est-à-dire autant que la variation naturelle entre signeurs. Cause : la note « forme »
  fait la moyenne sur 21 angles, et un seul doigt fautif y est dilué.
- **Orientation de la main** : la v2 la voit mal (1/20), car seules 2 inclinaisons la décrivaient.
- **Geste inachevé** : 0/20. La mesure de complétude ne marche pas sur ces gestes courts
  (16 à 24 images) ; à étudier directement sur les données.
- Nuisances : la v2 dérive un peu (6 à 7 points) avec la vitesse, les images perdues et le bruit.

## v2.1 (après le banc 20 signes)
1. **Composante « faute locale »** : l'angle le plus hors-norme (au lieu de la moyenne des 21) ;
   un seul doigt mal placé ressort.
2. **Orientation complète, insensible à la caméra penchée** : la direction de la caméra exprimée
   dans le repère de la main (axe du majeur, axe latéral, normale de la paume). Ajout de l'angle
   « rotation latérale » (main tournée à gauche/droite). Test : +10° moyen pour une main tournée
   de 30°, 0 pour une caméra penchée de 30°.

Synthétique v2.1 : 7 fautes sur 8 OK (index « faible »), rotation de la main de nouveau détectée
(effet 17 σ), vitesse et images perdues repassent OK ; le bruit capteur reste l'échec principal.

### Résultats v2.1 sur 20 signes (signes OK sur 20 : v2 → v2.1)

| dégradation | v2 | v2.1 | effet v2.1 | chute /100 v2.1 |
|---|---|---|---|---|
| flexion index | 7 | 7 | 1,12 σ (0,88) | −21 |
| flexion majeur | 5 | 6 | 1,45 σ (0,93) | −26 |
| flexion pouce | 11 | **13** | 2,03 σ (1,19) | −39 |
| rotation main | 1 | **11** | 1,84 σ (0,32) | −34 |
| tremblement | 6 | 5 | 1,87 σ | −34 |
| geste trop petit | 7 | 5 | 2,06 σ | −40 |
| hésitation | 20 | 20 | 5,94 σ | −86 |
| inachevé | 0 | 0 | 0,22 σ | −4 |
| vitesse (nuisance) | 17 | 17 | dérive 5,9 pts | |
| caméra penchée (nuisance) | 20 | 20 | 0 pt | |
| images perdues (nuisance) | 16 | 17 | 5,8 pts | |
| bruit capteur (nuisance) | 15 | **18** | 5,6 pts | |

Les deux corrections fonctionnent : l'orientation passe de 1 à 11 signes sur 20, et les fautes de
doigt pèsent plus (effet ×1,3 à ×1,7). La plupart des fautes ont maintenant un effet > 1 σ en
moyenne ; ce qui les fait encore classer « faibles » sur certains signes est surtout la
**monotonie** (spearman 0,7 à 0,8) : aux petites sévérités (10°, 20°), le score bouge à peine et
parfois dans le mauvais sens. Prochain chantier : la complétude (0/20) et la sensibilité aux
petites fautes, étudiées directement sur les données.

## Diagnostic sur les vraies données (20 signes reçus, banc v2.1 reproduit à l'identique)

**1. Pourquoi le geste inachevé n'est jamais détecté.** Mesuré sur le prototype de chaque signe :
d'une image à la suivante, les angles de la main ne bougent que de 0,03 à 0,13 écart-type
« entre signeurs ». Autrement dit, sur ces signes courts, **la forme de la main change très peu
pendant le geste** ; les différences entre personnes sont bien plus grandes que le mouvement
lui-même. Couper la fin du geste ne change donc presque rien à ce que voit le modèle.
La raison de fond : une langue des signes se décrit par **quatre paramètres** : la
*configuration* (forme de la main), l'*orientation*, l'*emplacement* (où, par rapport au corps)
et le *mouvement* (le trajet). Le prétraitement place le poignet à l'origine : il garde les deux
premiers et **jette les deux derniers**, qui portent justement le déroulé du geste.
→ Phase 2b : extraire l'emplacement du poignet par rapport aux épaules (`load_hand_and_location`,
fichiers `<signe>_loc.npz`) et l'ajouter au modèle.

**2. Pourquoi les petites fautes ne sont pas « monotones ».** Un bon geste de test n'est pas
exactement sur la moyenne : si son index est un peu moins plié que la moyenne, le plier de 10°
le **rapproche** de la norme et le score monte, ce qui est un comportement correct. La
non-monotonie aux petites sévérités vient en partie du banc lui-même. Amélioration prévue du
banc : appliquer la faute dans la direction qui éloigne de la norme, et mesurer la monotonie au-delà.

**3. Essai écarté** : ramener le prototype à la durée médiane des gestes (le médoïde de « who »
fait 64 images pour une médiane de 20). Résultat mitigé (pouce 13 → 15, mais index 7 → 3) :
non retenu.

## Phase 2b : essais sur les vraies données (signes OK sur 20)

Toutes les colonnes utilisent le banc corrigé (flexions « loin de la norme »).
**A** = v2.1. **B** = A + prototype réparé + complétude recalibrée. **C** = B + emplacement du poignet.

| dégradation | A | B | C | commentaire |
|---|---|---|---|---|
| flexion index | 8 | 4 | 3 | effet 1,20 → 0,6 σ |
| flexion majeur | 6 | 3 | 3 | |
| flexion pouce | 14 | 15 | 15 | |
| rotation main | 11 | 9 | 10 | |
| tremblement | 5 | 8 | 5 | |
| geste trop petit | 7 | 4 | 6 | |
| hésitation | 20 | 20 | 19 | |
| inachevé | 0 (spearman 0,27) | 0 (0,46) | 0 (0,49) | la complétude réagit enfin, mais trop faiblement |
| vitesse (nuisance) | 17 | 14 | 15 | |
| images perdues (nuisance) | 17 | 14 | 16 | |
| bruit capteur (nuisance) | 18 | 19 | 19 | |

**Corrections retenues** (elles réparent de vrais défauts, même si le banc ne les récompense pas partout) :
- *Prototype réparé.* Le médoïde de plusieurs signes faisait **186 à 196 images** pour des gestes
  de ~20 (main restée visible avant ou après le signe) : le « geste moyen » était un geste étiré et
  flou. Les références aberrantes (moins de 0,3× ou plus de 3× la durée médiane) sont maintenant
  écartées, et le médoïde est choisi parmi les gestes de durée normale. `can_judge()` refuse aussi
  les séquences trop longues.
- *Complétude* : DTW à fin libre sans tolérance, sur la durée réelle du geste. Corrélation avec la
  part coupée : 0,27 → 0,46 à 0,49.
- *Emplacement* : le poignet par rapport aux épaules (`--emplacement`), dans le repère des épaules.
  Utilisé par `coach_v2.py` quand `<signe>_loc.npz` existe.

**Ce que ça nous apprend.** Chaque correction manuelle gagne d'un côté et perd de l'autre :
les fautes de doigt baissent dès que la note de complétude, plus fine, ajoute sa propre variabilité
à la note globale. Sur ces gestes courts, la variabilité naturelle entre signeurs est grande par
rapport aux fautes, et une somme de notes faites à la main plafonne. Les écarts de ±3 signes entre
colonnes sont aussi en partie du bruit (5 gestes de test par signe).
→ C'est l'argument pour la **phase 3** : apprendre la représentation du geste (encodeur
auto-supervisé sur beaucoup plus de données) plutôt que l'ajuster à la main.

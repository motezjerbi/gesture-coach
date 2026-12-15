# Précision des doigts (scoreur v3)

## Le problème
Avec la v2, un index ou un majeur plié de 45° n'était signalé qu'une fois sur trois
(« faute ou incertain » : 31 % et 36 %), contre 59 % pour le pouce.

## Diagnostic (20 signes, ~50 natifs par signe)
Variabilité naturelle entre signeurs, à geste aligné (écart-type, en degrés) :

| doigt | par articulation (base / milieu / bout) | courbure totale (somme des 3) |
|---|---|---|
| pouce | ~7 / 5 / 6 | **13** |
| index | ~14 / 18 / 10 | **26** |
| majeur | ~18 / 28 / 14 | **30** (37 si les 3 articulations étaient indépendantes) |
| annulaire / auriculaire | | 36 / 35 (45 / 46) |

1. **Une faute de 45° sur l'index reste dans la norme.** Elle vaut ~1,7 écart-type de la
   courbure de l'index, contre ~3,5 pour le pouce. Les natifs plient eux-mêmes l'index et le
   majeur de façons très différentes. Ce n'est donc pas un défaut de code : c'est la limite
   de ce qu'on peut distinguer à 45°.
2. **La v2 diluait la faute.** La « faute locale » prenait l'angle le plus hors-norme parmi
   24 angles. Or certains angles (bout des doigts, milieu du majeur) sont très variables, si bien
   que chez un natif, l'un d'eux est presque toujours à ~2 σ. Un index à 1,5 σ ne dépassait pas
   ce bruit de fond.
3. **MediaPipe répartit mal la flexion entre les articulations**, mais la somme reste plus
   stable : la courbure totale d'un doigt varie moins que ses articulations prises une à une
   (majeur : 30° au lieu de 37°).
4. Plusieurs signes ont **deux variantes de forme** chez les natifs. Par exemple, pour *bye*,
   l'index est courbé en moyenne de 53° dans un groupe et de 27° dans l'autre ; pour *donkey*,
   de 47° et de 89°.

## La v3 (`FingerManifoldScorer`, `src/manifold.py`)
Seule la composante « faute locale » change :
- 5 nouvelles mesures : la **courbure totale de chaque doigt**, avec sa propre bande normale ;
- chacun des 29 écarts (24 angles + 5 doigts) est comparé à la distribution **du même
  écart chez les natifs**, en leave-one-out, puis on garde le pire. Un doigt ne ressort que
  s'il est inhabituel **pour ce doigt** ;
- nouveau conseil, `finger_report()` / `explain()` : « index : pas assez plié sur l'ensemble du
  geste (inhabituel pour ce doigt : 2,4 σ) ».

## Résultats (20 signes, 214 natifs mis de côté, `evaluate_reliability.py --emplacement`)
Mesure sans seuil d'abord : l'AUC, c'est-à-dire la probabilité qu'un geste fautif soit jugé
plus suspect qu'un natif (0,5 = au hasard, 1 = parfait). Les écarts ont été mesurés sur les
mêmes gestes, avec des intervalles de confiance à 90 % (bootstrap).

| faute (sévérité moyenne) | AUC v2 | AUC v3 | gain v3 − v2 [IC 90 %] |
|---|---|---|---|
| index 45° | 0,634 | 0,660 | **+0,026** [+0,013 ; +0,038] |
| majeur 45° | 0,629 | 0,653 | **+0,025** [+0,013 ; +0,039] |
| pouce 45° | 0,818 | 0,882 | **+0,064** [+0,048 ; +0,080] |
| rotation main 30° | 0,643 | 0,650 | +0,007 (non significatif) |
| hésitation | 0,876 | 0,857 | −0,018 [−0,028 ; −0,010] |
| geste trop petit | 0,739 | 0,725 | −0,014 [−0,024 ; −0,005] |

Seuil de détection : part des gestes signalés « faute ou incertain » selon l'angle de la faute.

| doigt | 30° v2 → v3 | 60° | 90° |
|---|---|---|---|
| index | 25 → 30 % | 44 → **58** % | 62 → **77** % |
| majeur | 27 → 31 % | 48 → **56** % | 60 → **71** % |
| pouce | 43 → 56 % | 79 → **92** % | 91 → **99,5** % |

Verdicts du coach v3 (même protocole que `RELIABILITY.md`) :

| catégorie | faute % v2 → v3 | faute ou incertain % v2 → v3 |
|---|---|---|
| **natifs mis de côté** | 1 → **3** (garantie ≤ 5) | 18 → 20 |
| flexion index 45° | 4 → 11 | 31 → **38** |
| flexion majeur 45° | 7 → 15 | 36 → **39** |
| flexion pouce 45° | 19 → 35 | 59 → **78** |
| hésitation | 37 → 41 | 80 → 80 |
| nuisances | 0-2 → 1-5 | 14-21 → 15-24 |
| vidéos très bruitées | abstention 82 / 98 % (inchangé) | |

**Lecture.**
- La v3 voit mieux les doigts, et le pouce nettement mieux. Pour l'index et le majeur, le gain
  est réel (significatif) mais modeste à 45°, et devient franc à partir de 60°.
- La garantie tient toujours : 3 % de fausses « fautes » chez les natifs, pour ≤ 5 % promis.
  La v2 était trop prudente (1 %) ; la v3 utilise mieux la marge autorisée.
- Coût : une légère baisse sur l'hésitation et le geste trop petit (−0,01 à −0,02 d'AUC).

## Essais écartés (mesurés, documentés)
- **Bande robuste** (médiane et MAD au lieu de la moyenne et de l'écart-type) : pas mieux
  que la v3 (index +0,021, non significatif), et moins bonne sur le pouce et le geste trop petit.
- **Une zone normale par variante du signe** (2 groupes de natifs par k-médoïdes, le geste
  jugé contre la variante la plus proche) : index +0,040 [+0,010 ; +0,072] contre v2, donc pas
  clairement mieux que la v3 seule, pour un calcul deux fois plus long. L'idée reste
  intéressante pour le conseil (« vous faites la variante B ») ; à retenter avec plus de natifs
  par signe.

## Ce qui reste
À 45°, l'index et le majeur restent difficiles, parce que les natifs varient eux-mêmes autant.
Les pistes : plus de natifs par signe (les bandes deviennent plus précises), des variantes
apprises sur l'archive complète, ou une caméra de meilleure qualité (la profondeur
estimée par MediaPipe est le point faible quand les doigts pointent vers la caméra).

Reproduire : `python scripts/evaluate_reliability.py --signs <20 signes> --emplacement --scorer v3`
(comparer avec `--scorer v2`). Banc : `python scripts/run_benchmark.py --scorers v2,v3 --emplacement`.

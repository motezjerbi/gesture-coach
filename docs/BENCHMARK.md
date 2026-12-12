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

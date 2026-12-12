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

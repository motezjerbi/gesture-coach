# Reconnaissance automatique du signe

Demande de Lolo : « je veux que l'agent détecte le geste intelligemment, pas de sélection ».
On dépose une vidéo ; le coach **devine** quel signe a été fait, puis le juge avec le coach de ce signe.

## Comment ça marche
1. La vidéo est lue (main + épaules), la préparation et les pauses sont retirées (comme pour le jugement).
2. Un petit réseau de neurones (`src/recognizer.py`, `SignNet`) lit la suite des 24 caractéristiques
   de la main (22 angles + emplacement du poignet par rapport aux épaules), ramenée à 32 instants.
   Trois couches de convolutions dans le temps, puis moyenne et maximum sur le temps, puis une
   probabilité pour chacun des 21 signes appris.
3. Entraînement (`scripts/train_recognizer.py`, ~5 min sur CPU) avec des gestes **abîmés exprès**
   pour ressembler à une vidéo perso : plus lent / plus rapide, répété 1 à 3 fois avec des pauses,
   caméra penchée, bruit, début et fin coupés.
4. Si la meilleure probabilité est sous **40 %**, le coach dit qu'il n'est pas sûr et demande de choisir.

Le modèle n'est **pas** dans git (dossier `models/`, comme les données) : chacun l'entraîne une fois.

## Ce qu'on a mesuré
Natifs jamais vus pendant l'entraînement (20 % de chaque signe mis de côté) :

| Méthode | Bon signe (top 1) | Bon signe dans le top 3 |
|---|---|---|
| Zones normales du coach (une par signe) | 30 % | — |
| Plus proche voisin DTW | 79 % | — |
| **Réseau SignNet (retenu)** | **84,8 %** | **92,6 %** |
| SignNet, natifs mis au format vidéo perso (lent, répété, pauses) | 83,5 % | — |

Signe **inconnu** (4 signes retirés de l'entraînement, présentés ensuite) :

| Seuil | Signe inconnu refusé | Signe connu accepté |
|---|---|---|
| 0,4 (retenu) | 42 % | 88 % |
| 0,5 | 56 % | 81 % |

Un signe inconnu est donc souvent pris pour un signe connu : c'est pourquoi l'interface montre
toujours les **3 meilleurs candidats** et laisse corriger en un clic.

## Sur les vidéos de Lolo
| Vidéo | Proposé | Réalité |
|---|---|---|
| drink (à vide, 3e essai) | **drink 50 %**, pretend 9 %, listen 8 % | ✅ drink |
| drink (2e essai) | nuts 18 %, drink 15 %, listen 13 % → « pas sûr » | drink, dans le top 3 |
| bye | fireman 75 %, brown 8 %, listen 1 % | ❌ bye |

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

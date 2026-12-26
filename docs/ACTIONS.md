# Actions du quotidien

Reconnaît ce que fait chaque personne d'une vidéo : manger, boire, téléphoner, regarder son téléphone,
fumer, lire, se brosser les dents, ou « autre chose ». Indépendant du coach de signes.

## Utiliser
```
python scripts/reconnaitre_actions.py --demo          # 8 vraies vidéos téléchargées
python scripts/reconnaitre_actions.py ma_video.mp4    # ajoutez --strict pour moins de fausses alertes
python scripts/reconnaitre_actions.py --camera v.mp4  # caméra fixe, personnes éloignées (plus lent)
streamlit run app.py                                  # page « Actions du quotidien » à gauche
```
Sans carte graphique : environ 1 s de calcul par personne et par seconde de vidéo (4 cœurs).

## Comment ça marche
1. Détection des personnes (Faster R-CNN MobileNet, torchvision), puis suivi par recouvrement des cadres.
2. Pour chaque personne, un extrait de 2,1 s (16 images) toutes les secondes environ.
3. MViT v2, déjà entraîné sur Kinetics-400, décrit l'extrait. Il n'est pas modifié.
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
| Mode caméra (`--camera`) | 61 % | 15 | 61 | 60 | 81 | 75 |

Actions, avec la position de la personne donnée par l'annotation :

| | Extraits reconnus | Personnes différentes |
|---|---|---|
| Lire | 19 sur 23 | 3 |
| Téléphoner | 1 sur 23 | 3 |
| Regarder son téléphone | 0 sur 20 (la moitié prise pour « lire ») | 3 |
| Fausses alertes sur les autres activités | 4,7 % des 170 extraits | 100 |

- Très peu de personnes par action : ces chiffres donnent une tendance, pas un taux précis.
- Quelques « fausses alertes » sont justes à l'image (un homme qui lit, un autre avec un café), mais non annotées.
- Manger, boire et fumer ne sont pas annotés dans MEVA : non mesurés sur caméra fixe.
- Zoomer sur le haut du corps a été essayé : 2 sur 23 et 2 sur 20 au téléphone, plus de fausses alertes (7,6 %).
  Non retenu.
- Piste suivante : ajouter à l'apprentissage des exemples filmés par des caméras fixes.

## Limites
- **Pas utilisable pour surveiller le téléphone sur caméra fixe** : voir le tableau ci-dessus.
- Les fausses alertes sont comptées par extrait de 2 s : sur une caméra qui tourne en continu, elles s'accumulent.
- « Boire » est appris sur des vidéos d'alcool (petits verres, bière, vin) : l'eau ou le café restent à vérifier.
- Quand on mange et boit à la même table, les deux se confondent.
- Au-delà de 4 personnes, elles sont jugées à tour de rôle : dans une foule, une action courte peut être manquée.
- Les numéros de personne peuvent changer si quelqu'un est caché ou si le plan change.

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

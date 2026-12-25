# Actions du quotidien

Reconnaît ce que fait chaque personne d'une vidéo : manger, boire, téléphoner, regarder son téléphone,
fumer, lire, se brosser les dents, ou « autre chose ». Indépendant du coach de signes.

## Utiliser
```
python scripts/reconnaitre_actions.py --demo          # 8 vraies vidéos téléchargées
python scripts/reconnaitre_actions.py ma_video.mp4    # ajoutez --strict pour moins de fausses alertes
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

## Limites
- **Vidéosurveillance non mesurée.** « De loin » est simulé en réduisant l'image. Une vraie caméra ajoute la vue
  plongeante, la nuit, la compression et les gens cachés. Il faut des vidéos de ce type pour le savoir.
- Les fausses alertes sont comptées par extrait de 2 s : sur une caméra qui tourne en continu, elles s'accumulent.
- « Boire » est appris sur des vidéos d'alcool (petits verres, bière, vin) : l'eau ou le café restent à vérifier.
- Quand on mange et boit à la même table, les deux se confondent.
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

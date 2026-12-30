# Montrer Gesture Coach

## Une page à envoyer
```
python scripts/creer_demo.py
```
Crée `outputs/demo/gesture-coach-demo.html` : un seul fichier (environ 11 Mo), qui s'ouvre dans un navigateur sans rien
installer. Il contient les deux vidéos d'exemple, une frise par personne, le journal et les limites mesurées.
Avec votre vidéo : `python scripts/creer_demo.py ma_video.mp4 "Mon titre"`.

## En direct
```
streamlit run accueil.py
```
Choisir une vidéo d'exemple ou déposer la sienne. Le bouton « Télécharger la page à montrer » crée la même page pour elle.

## À dire clairement
- C'est un prototype : 46 personnes au téléphone repérées sur 78, 55 moments de lecture trouvés sur 91.
- 31 alertes du journal sur 76 étaient fausses : chaque alerte se vérifie à l'œil.
- Ces chiffres sont écrits dans `assets/demo.html` : les mettre à jour après une nouvelle mesure ([ACTIONS.md](ACTIONS.md)).
- La page contient la vidéo : ne l'envoyer qu'avec l'accord des personnes filmées.

## État (30/12/2026) : en pause
Lolo préfère améliorer d'abord le modèle, le produit viendra ensuite.
- Fait : page autonome, journal illustré, nouvelle entrée `accueil.py`, tests. Essayé avec le modèle de base seulement.
- Reste à faire : relire l'apparence de la page et de l'application, essayer avec le modèle réentraîné, mettre à jour les
  chiffres de `assets/demo.html`, de la page d'analyse et de ce document, puis ouvrir la pull request.

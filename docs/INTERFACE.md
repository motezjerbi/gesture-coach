# Interface de test (dans le navigateur)

Pas besoin de taper des commandes pour tester le coach : une seule commande ouvre une page web
locale (rien n'est envoyé sur Internet, tout tourne sur votre PC).

## Lancer
Dans le terminal Ubuntu (WSL), une commande à la fois :
```
cd /mnt/c/Users/user/gesture-coach
```
```
source ~/gc-venv/bin/activate
```
```
git pull origin claude/project-thread-qdpawd
```
```
pip install -r requirements.txt
```
```
python scripts/train_recognizer.py
```
(une seule fois, ~30 min pour 80 signes : apprend à reconnaître les signes ; à refaire seulement si on ajoute des signes)
```
streamlit run app.py
```
Puis ouvrez **http://localhost:8501** dans votre navigateur Windows (Chrome, Edge…).
Pour arrêter : revenez dans le terminal et appuyez sur `Ctrl + C`.

La première fois qu'un signe est jugé, son coach se construit (~30 s). Ensuite c'est immédiat.

## Ce qu'on peut faire
**Barre de gauche** : position de la main par rapport au corps (à garder cochée), état de la reconnaissance automatique.

**Onglet « Tester avec un geste de natif »** : choisir un signe, puis des gestes de signeurs natifs que le coach n'a
jamais vus. On peut en abîmer un volontairement (index trop plié, hésitation, main tournée…)
et régler l'intensité, puis cliquer sur **Juger ce geste**. C'est la façon la plus simple de
voir le coach réagir (ou de le prendre en défaut).

![Onglet natif](img/interface_natif.png)

**Onglet « Ma vidéo »** : déposer une vidéo où vous faites le signe (téléphone ou webcam).
Conseils : main **et épaules** visibles, bonne lumière, un seul signe par vidéo, quelques
secondes. Le coach détecte la main et les épaules image par image, puis juge.
On peut aussi déposer un fichier `.parquet` déjà extrait.

**Aucun signe à choisir** : le coach le reconnaît tout seul (étape « 1. Signe reconnu », avec sa
confiance et les 2 signes suivants), puis le juge directement (étape « 2. Jugement »). Sous le seuil de
confiance (30 % avec 80 signes), il prévient que le jugement est à prendre avec prudence. Une correction reste possible
dans « Ce n'est pas le bon signe ? (facultatif) », repliée par défaut. Fiabilité de la reconnaissance : [RECOGNITION.md](RECOGNITION.md).

![Reconnaissance automatique](img/interface_reconnaissance.png)

**Apprendre votre style** : en bas du résultat, « 3. Aider le coach à vous reconnaître » garde la
vidéo avec le bon signe (seulement les points, sur votre PC). Après quelques vidéos, cliquez à gauche
sur « Adapter la reconnaissance à mes vidéos ». Détails : [RECOGNITION.md](RECOGNITION.md).

![Onglet vidéo](img/interface_video.png)

## Bien filmer
- Un seul « bye » court, comme les natifs (environ 1 seconde, 1 ou 2 allers-retours).
- Téléphone posé et immobile, haut du corps visible (épaules), main à hauteur d'épaule.
- Portrait ou paysage, peu importe.
- Les signes se font **à vide** : pas d'objet dans la main (pour « drink », main en C comme si
  elle tenait un verre). Un objet cache les doigts et le coach refuse de noter.

## Lire le résultat
- **Verdict** : ✅ conforme · 🟡 incertain (refaites le geste) · ❌ faute probable · ⚪ pas de note
  (vidéo trop courte, trop longue ou trop bruitée : le coach préfère se taire).
- **Plus typique que X % des natifs** : 50 % = un natif moyen. Sous 20 %, le coach doute ;
  sous 5 %, il signale une faute. Un bon geste n'est classé « faute » qu'au plus 5 fois sur 100.
- **À corriger / À surveiller** : seulement les écarts au-dessus de 2 (inhabituels). Les petits
  écarts (sous 2, fréquents chez les natifs) sont rangés dans un menu repliable. Un seul aspect un
  peu hors norme ne fait pas une faute : le verdict juge l'ensemble du geste.
- **Geste entier** : si la vidéo est longue, le coach retire la main immobile avant et après le
  signe, puis juge **tout le geste** par passages ; les conseils et le dessin viennent du passage
  le moins réussi.
- **Chaque doigt** et **les 5 aspects du geste** : 0 = typique, au-delà de 2 (ligne pointillée)
  = inhabituel.
- **Dessin** : votre main (rouge) et le natif le plus proche (bleu) au début, au milieu et à la fin
  des images jugées, alignées dans le temps et ramenées à la même taille.
- **Format** : portrait ou paysage, peu importe : la vidéo est ramenée au format des vidéos des natifs.

## Si ça bloque
- `libEGL.so.1: cannot open shared object file` en analysant une vidéo :
  `sudo apt install -y libegl1 libgles2` puis relancer.
- `streamlit: command not found` : le venv n'est pas activé (`source ~/gc-venv/bin/activate`).
- La page ne s'ouvre pas : vérifier que le terminal affiche `Local URL: http://localhost:8501`.
- « Épaules non détectées » : reculez pour que le haut du corps soit dans l'image ; sinon le
  coach juge seulement la forme de la main.

## Confiance basse : on demande avant de juger (23 décembre)

Premier essai de Lolo avec une vidéo de test ASL Citizen : boxing reconnu « creditcard » à 11 %,
puis jugé « conforme » comme creditcard, ce qui est trompeur. Désormais, quand la confiance est
sous le seuil, l'application ne juge rien tout de suite : elle propose les 3 signes les plus
probables (ou un autre signe) et juge seulement celui que l'utilisateur choisit. Au-dessus du
seuil, rien ne change (signe jugé directement, correction facultative).

Le modèle est rechargé dès qu'un fichier de modèle change (plus besoin de relancer l'application
après un entraînement) ; la barre de gauche dit s'il s'agit du modèle à une ou deux mains.
`scripts/essai_videos_citizen.py` reconnaît les vidéos de test copiées par le même chemin que
l'application, et les compare à la mesure (points déjà extraits du même signeur).

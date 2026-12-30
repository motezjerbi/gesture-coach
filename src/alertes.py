"""Journal d'alertes : les actions reconnues qui durent, avec l'heure, la personne et une image.

    res = actions.analyse(video, modele)
    for a in alertes.journal(res, video): ...

Les images restent en memoire : rien n'est ecrit sur le disque. Une alerte se verifie a l'oeil, elle ne prouve rien.
"""
import collections
import cv2
import numpy as np
from src import actions as A

MIN_SECONDS = 6.0        # duree minimale d'une alerte, choisie sur les videos de reglage (docs/ACTIONS.md)
BRIEF_SECONDS = 1.0      # plus court : ignore ; entre les deux : « a verifier »
ALERT, BRIEF = "alerte", "a_verifier"
GAP = 2.0                # une hesitation plus courte ne coupe pas une alerte en deux
IMAGE_SIDE = 480         # cote maximal des images, en pixels
FAMILY = {"telephoner": A.PHONE, "ecran_telephone": A.PHONE}


def clock(seconds):
    """75.4 -> « 1:15 » ; au-dela d'une heure « 1:02:05 »."""
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def episodes(rows, min_seconds=MIN_SECONDS, actions=None):
    """Actions qui durent, pour une personne. rows : [(debut, fin, action, confiance)], comme dans res["pistes"].

    Les usages du telephone comptent ensemble. duree : temps ou l'action est vraiment reconnue, sans les hesitations.
    actions : seulement celles-la (noms de A.ACTIONS ou A.PHONE) ; None : toutes."""
    open_, done = {}, []
    for a, b, lab, conf in rows:
        fam = FAMILY.get(lab, lab)
        if fam in (A.OTHER, A.UNSURE) or (actions is not None and fam not in {FAMILY.get(x, x) for x in actions}):
            continue
        e = open_.get(fam)
        if e is None or a - e["fin"] > GAP:
            e = open_[fam] = dict(debut=a, fin=b, duree=0.0, confiance=0.0, sommet=0.0, noms=collections.Counter())
            done.append(e)
        e["fin"], e["duree"] = b, e["duree"] + b - a
        e["noms"][lab] += b - a
        if conf > e["confiance"]:
            e["confiance"], e["sommet"] = conf, (a + b) / 2
    out = []
    for e in done:
        if e["duree"] >= min_seconds - 1e-6:
            names = e.pop("noms")
            out.append(dict(e, action=max(names, key=names.get)))
    return out


def picture(img, box, side=IMAGE_SIDE):
    """La personne et ce qui l'entoure, encadree. Image RGB uint8."""
    x1, y1, x2, y2 = A.square(box, img.shape, 1.4)
    c = img[y1:y2, x1:x2].copy()
    k = min(side / max(c.shape[:2]), 3.0)
    c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    p, q = (((np.asarray(box[i:i + 2]) - [x1, y1]) * k).round().astype(int).tolist() for i in (0, 2))
    return cv2.rectangle(c, p, q, (230, 120, 20), 2)


def journal(res, video=None, min_seconds=MIN_SECONDS, actions=None, brief=True):
    """Alertes d'une analyse, dans l'ordre du temps. res : resultat de actions.analyse ; video : le meme fichier.

    Chaque alerte : dict(personne, action, nom, niveau, heure, debut, fin, duree, confiance, sommet, image).
    niveau : ALERT si l'action dure au moins min_seconds, sinon BRIEF, « a verifier » (absentes si brief=False).
    Temps en secondes depuis le debut de la video ; confiance de 0 a 1, a son sommet ; image RGB (None sans video)."""
    out = [dict(e, personne=t, nom=A.NAMES.get(e["action"], e["action"]), heure=clock(e["debut"]), image=None,
                niveau=ALERT if e["duree"] >= min_seconds - 1e-6 else BRIEF)
           for t, rows in res["pistes"].items()
           for e in episodes(rows, min(BRIEF_SECONDS, min_seconds) if brief else min_seconds, actions)]
    out.sort(key=lambda e: (e["debut"], e["personne"]))
    if video is None or not out:
        return out
    tracks, want = {t.id: t for t in res["suivi"].tracks}, collections.defaultdict(list)
    for e in out:
        t = tracks[e["personne"]]
        # image la plus proche du sommet ou la personne est suivie
        f = min((k for k in range(int(e["debut"] * A.CLIP_FPS), int(e["fin"] * A.CLIP_FPS) + 1) if t.box_at(k) is not None),
                key=lambda k: abs(k - e["sommet"] * A.CLIP_FPS), default=None)
        if f is not None:
            want[f].append(e)
    for f, (_, img) in enumerate(A.iter_frames(video, max_side=A.CAMERA_SIDE)):
        for e in want.pop(f, ()):
            e["image"] = picture(img, tracks[e["personne"]].box_at(f))
        if not want:
            break
    return out

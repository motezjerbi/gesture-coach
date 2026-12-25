"""Video annotee : un cadre et une action par personne."""
import pathlib

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src import actions as A

COLORS = [(230, 120, 30), (40, 130, 220), (30, 160, 110), (200, 80, 160), (150, 110, 230), (200, 160, 30)]


def label_at(rows, t):
    for a, b, lab, conf in rows:
        if a <= t < b:
            return lab, conf
    return None


def text_of(lab, conf):
    if lab == A.UNSURE:
        return "incertain"
    return f"{A.ACTIONS[lab]} {100 * conf:.0f} %"


def draw(img, items):
    """items : [(numero, boite, texte)]"""
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(max(14, img.shape[0] // 28))
    for tid, box, txt in items:
        col = COLORS[(tid - 1) % len(COLORS)]
        x1, y1, x2, y2 = [float(v) for v in box]
        d.rectangle((x1, y1, x2, y2), outline=col, width=3)
        txt = f"P{tid} : {txt}"
        l, t, r, b = d.textbbox((0, 0), txt, font=font)
        w, h = r - l + 10, b - t + 8
        x = min(max(x1, 0), max(img.shape[1] - w, 0))
        y = max(y1 - h, 0)
        d.rectangle((x, y, x + w, y + h), fill=col)
        d.text((x + 5 - l, y + 4 - t), txt, fill="white", font=font)
    return np.asarray(im)


def write(path, result, out, fps=25):
    """Ecrit un .webm (VP8), lisible dans un navigateur et sous Windows."""
    out = pathlib.Path(out)
    tracks = {t.id: t for t in result["suivi"].tracks if t.id in result["pistes"]}
    wr = None
    for t, img in A.iter_frames(path, fps=fps):
        items = []
        for tid, tr in tracks.items():
            box, lab = tr.box_at(t * A.CLIP_FPS), label_at(result["pistes"][tid], t)
            if box is not None and lab:
                items.append((tid, box, text_of(*lab)))
        img = draw(img, items) if items else img
        if wr is None:
            h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
            wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))
            if not wr.isOpened():
                raise RuntimeError("ecriture video impossible (codec VP8 absent d'OpenCV)")
        wr.write(cv2.cvtColor(img[:h, :w], cv2.COLOR_RGB2BGR))
    if wr:
        wr.release()
    return out

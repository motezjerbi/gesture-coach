"""Reconnaissance d'actions du quotidien (manger, boire, telephoner...) pour chaque personne d'une video.

Chaine : video -> personnes detectees -> suivi -> extrait de ~2 s par personne -> MViT v2 (deja
entraine sur 400 actions, Kinetics-400) -> petite couche lineaire apprise par scripts/train_actions.py.

Personne n'est identifie : les numeros de personne ne valent que pour la video en cours, et
aucune image de visage ni empreinte n'est enregistree.
"""
from dataclasses import dataclass, field
import pathlib

import cv2
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
HEAD_FILE = ROOT / "assets/actions_head.npz"

ACTIONS = {"manger": "manger", "boire": "boire", "telephoner": "téléphoner",
           "ecran_telephone": "regarder son téléphone", "fumer": "fumer", "lire": "lire",
           "brosser_dents": "se brosser les dents", "autre": "autre chose"}
OTHER = "autre"
UNSURE = "incertain"

CLIP_LEN = 16        # images par extrait, comme a l'entrainement de MViT
CLIP_FPS = 7.5       # 16 images a 7,5 images/s = 2,1 s
SIZE = 224
MAX_SIDE = 960       # les images plus grandes sont reduites (vitesse, memoire)
STRICT = 0.8         # mode strict : moins de fausses alertes, plus de « incertain »
DET_EVERY = 4        # detection des personnes toutes les 4 images gardees (~0,5 s)
MIN_HEIGHT = 40      # en dessous (pixels), une personne est trop petite pour etre jugee


# ---------------- lecture ----------------
def iter_frames(path, fps=CLIP_FPS, max_side=MAX_SIDE):
    """Donne (temps en s, image RGB uint8) a une cadence fixe, quelle que soit celle de la video."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"video illisible : {path}")
    src = cap.get(cv2.CAP_PROP_FPS)
    src = src if 1 <= src <= 240 else 30.0
    i, k = 0, 0
    try:
        while cap.grab():
            if i / src + 1e-6 >= k / fps:
                ok, img = cap.retrieve()
                if not ok:
                    break
                s = max_side / max(img.shape[:2])
                if s < 1:
                    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                while i / src + 1e-6 >= k / fps:      # video plus lente que fps : image repetee
                    yield k / fps, img
                    k += 1
            i += 1
    finally:
        cap.release()


# ---------------- personnes ----------------
def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


@dataclass
class Track:
    id: int
    boxes: dict = field(default_factory=dict)   # numero d'image -> boite (x1, y1, x2, y2)

    @property
    def last(self):
        return max(self.boxes)

    def box_at(self, f):
        """Boite a l'image f, interpolee entre deux detections ; None hors de la piste."""
        ks = sorted(self.boxes)
        if f < ks[0] or f > ks[-1] + DET_EVERY:
            return None
        return np.array([np.interp(f, ks, [self.boxes[k][i] for k in ks]) for i in range(4)])


class Tracker:
    """Suivi simple : chaque detection prolonge la piste qui la recouvre le mieux."""

    def __init__(self, min_iou=0.3, max_gap=3 * DET_EVERY):
        self.min_iou, self.max_gap, self.tracks = min_iou, max_gap, []

    def update(self, f, boxes):
        live = [t for t in self.tracks if f - t.last <= self.max_gap]
        pairs = sorted(((iou(t.boxes[t.last], b), i, j) for i, t in enumerate(live)
                        for j, b in enumerate(boxes)), reverse=True)
        ti, bj = set(), set()
        for v, i, j in pairs:
            if v < self.min_iou:
                break
            if i not in ti and j not in bj:
                live[i].boxes[f] = np.asarray(boxes[j], float)
                ti.add(i), bj.add(j)
        for j, b in enumerate(boxes):
            if j not in bj:
                self.tracks.append(Track(len(self.tracks) + 1, {f: np.asarray(b, float)}))


def square(box, shape, margin=1.15):
    """Carre autour de la boite, decale pour rester dans l'image quand c'est possible."""
    h, w = shape[:2]
    side = max(box[2] - box[0], box[3] - box[1]) * margin
    out = []
    for lo, hi, n in ((box[0], box[2], w), (box[1], box[3], h)):
        s = min(side, n)
        a = min(max((lo + hi) / 2 - s / 2, 0), n - s)
        out.append((int(round(a)), int(round(a + s))))
    (x1, x2), (y1, y2) = out
    return x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)


def crop_clip(frames, box, low_height=None):
    """(CLIP_LEN, 224, 224, 3) uint8 centre sur la personne, bandes noires si le carre deborde.
    low_height : simule une personne vue de loin, haute de low_height pixels."""
    x1, y1, x2, y2 = square(box, frames[0].shape)
    out = np.zeros((len(frames), SIZE, SIZE, 3), np.uint8)
    s = SIZE / max(x2 - x1, y2 - y1)
    w, h = max(1, round((x2 - x1) * s)), max(1, round((y2 - y1) * s))
    ox, oy = (SIZE - w) // 2, (SIZE - h) // 2
    for i, f in enumerate(frames):
        c = f[y1:y2, x1:x2]
        if low_height:
            r = low_height / max(box[3] - box[1], 1)
            if r < 1:
                c = cv2.resize(c, None, fx=max(r, 2 / c.shape[1]), fy=max(r, 2 / c.shape[0]),
                               interpolation=cv2.INTER_AREA)
        out[i, oy:oy + h, ox:ox + w] = cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR)
    return out


# ---------------- modeles ----------------
class ActionModel:
    def __init__(self, head=HEAD_FILE, device=None):
        from torchvision.models.detection import (FasterRCNN_MobileNet_V3_Large_320_FPN_Weights as DW,
                                                  fasterrcnn_mobilenet_v3_large_320_fpn)
        from torchvision.models.video import MViT_V2_S_Weights as VW, mvit_v2_s
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = mvit_v2_s(weights=VW.DEFAULT, progress=False)
        self.net.head = torch.nn.Identity()
        self.net.eval().to(self.device)
        self.det = fasterrcnn_mobilenet_v3_large_320_fpn(weights=DW.DEFAULT, progress=False)
        self.det.eval().to(self.device)
        self.head = None
        if head is not None:
            z = np.load(head)
            self.head = (z["W"], z["b"], [str(c) for c in z["classes"]], float(z["seuil"]))

    @torch.inference_mode()
    def people(self, img, min_score=0.6, min_height=MIN_HEIGHT):
        x = torch.from_numpy(img).to(self.device).permute(2, 0, 1).float() / 255
        r = self.det([x])[0]
        ok = (r["labels"] == 1) & (r["scores"] >= min_score)
        b = r["boxes"][ok].cpu().numpy()
        return [x for x in b if x[3] - x[1] >= min_height]

    @torch.inference_mode()
    def embed(self, clips, batch=4):
        """Extraits uint8 (N, 16, 224, 224, 3) -> description (N, 768)."""
        out = []
        for i in range(0, len(clips), batch):
            x = torch.from_numpy(np.stack(clips[i:i + batch])).to(self.device)
            x = (x.permute(0, 4, 1, 2, 3).float() / 255 - 0.45) / 0.225
            out.append(self.net(x).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), np.float32)

    def classify(self, emb):
        W, b, classes, _ = self.head
        z = normalize(emb) @ W.T + b
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)


def normalize(emb):
    return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)


def decide(p, classes, threshold):
    """Classe retenue, ou « incertain » sous le seuil."""
    i = int(np.argmax(p))
    return classes[i] if p[i] >= threshold else UNSURE


def smooth(probs):
    """Moyenne avec les extraits voisins de la meme personne : evite les etiquettes qui clignotent."""
    p = np.asarray(probs)
    q = np.pad(p, ((1, 1), (0, 0)), mode="edge")
    return (q[:-2] + 2 * q[1:-1] + q[2:]) / 4


def segments(rows):
    """[(debut, fin, action)] tries -> memes actions consecutives fusionnees."""
    out = []
    for a, b, lab in rows:
        if out and out[-1][2] == lab and a <= out[-1][1] + 1e-6:
            out[-1][1] = max(b, out[-1][1])
        else:
            if out and a < out[-1][1]:
                out[-1][1] = a
            out.append([a, b, lab])
    return [tuple(r) for r in out]


# ---------------- video complete ----------------
def analyse(path, model, step=1.0, max_people=6, progress=None, strict=False):
    """Suit chaque personne et reconnait son action toutes les `step` secondes.

    Renvoie {"pistes": {id: [(debut, fin, action, confiance)]}, "suivi": Tracker, "duree": s}."""
    hop = max(1, round(step * CLIP_FPS))
    step = hop / CLIP_FPS          # duree exacte, sinon de petits trous separent les segments
    tracker, buf, found, f, last_t = Tracker(), [], {}, -1, 0.0

    def run(end):
        start = end - len(buf) + 1
        todo = []
        for t in tracker.tracks:
            bs = [b for b in (t.box_at(k) for k in range(start, end + 1)) if b is not None]
            if len(bs) >= CLIP_LEN // 2:
                bs = np.array(bs)
                box = np.r_[bs[:, :2].min(0), bs[:, 2:].max(0)]
                todo.append((np.median(bs[:, 3] - bs[:, 1]), t.id, box))
        todo = sorted(todo, key=lambda r: -r[0])[:max_people]
        frames = buf + [buf[-1]] * (CLIP_LEN - len(buf))
        for (_, tid, _), p in zip(todo, model.classify(model.embed([crop_clip(frames, b) for _, _, b in todo]))
                                  if todo else []):
            found.setdefault(tid, []).append((start / CLIP_FPS, (end + 1) / CLIP_FPS, p))

    for f, (last_t, img) in enumerate(iter_frames(path)):
        if f % DET_EVERY == 0:
            tracker.update(f, model.people(img))
        buf = (buf + [img])[-CLIP_LEN:]
        if f >= CLIP_LEN - 1 and (f - CLIP_LEN + 1) % hop == 0:
            run(f)
            if progress:
                progress(last_t)
    if f < 0:
        raise ValueError(f"video vide : {path}")
    if f < CLIP_LEN - 1:
        run(f)

    classes, thr = model.head[2], model.head[3]
    if strict:
        thr = max(thr, STRICT)
    tracks = {}
    for tid, rows in found.items():
        ps = smooth([r[2] for r in rows])
        out = []
        for i, ((a, b, _), p) in enumerate(zip(rows, ps)):
            # chaque extrait compte pour l'intervalle autour de son centre
            mid = (a + b) / 2
            lo = a if i == 0 else mid - step / 2
            hi = b if i == len(rows) - 1 else mid + step / 2
            out.append((lo, hi, decide(p, classes, thr), float(p.max())))
        tracks[tid] = out
    return {"pistes": tracks, "suivi": tracker, "duree": (f + 1) / CLIP_FPS}

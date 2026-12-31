"""Reconnaissance d'actions du quotidien (manger, boire, telephoner...) pour chaque personne d'une video.

Chaine : video -> personnes detectees -> suivi -> extrait de ~2 s par personne -> MViT v2 (deja
entraine sur 400 actions, Kinetics-400) -> petite couche lineaire apprise par scripts/train_actions.py.
Si models/gpu2/mvit_actions.pt (ou models/gpu/) existe (scripts/kaggle_gpu.py), ce MViT reentraine en entier remplace les deux.

Personne n'est identifie : les numeros de personne ne valent que pour la video en cours, et
aucune image de visage ni empreinte n'est enregistree.
"""
from dataclasses import dataclass, field
import bisect
from functools import partial
import itertools
import pathlib

import cv2
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
HEAD_FILE = ROOT / "assets/actions_head.npz"
CAMERA_HEAD_FILE = ROOT / "assets/actions_head_camera.npz"   # appris aussi sur des cameras fixes (train_camera.py)
# MViT reentraine en entier (train_gpu.py), facultatif : le deuxieme entrainement s'il est la, sinon le premier
CLOSE_FILE = ROOT / "models/gros_plan/mvit_gros_plan.pt"    # deuxieme modele : visage et mains, pour le telephone
CLOSE_FROM = 0.10        # en dessous, le premier modele exclut le telephone : gros plan inutile, calcul economise
THIRD_FILE = ROOT / "models/gpu3/mvit_actions.pt"          # troisieme entrainement ; utilise avec CLOSE_FILE
TOGETHER_PHONE = 0.58    # leur seuil du telephone, choisi sur le reglage (scripts/choisir_recette.py)
TOGETHER_FROM = 0.05     # et l'avis de l'image large en dessous duquel le gros plan est inutile (choisi de meme)
TUNED_FILES = [ROOT / f"models/{d}/mvit_actions.pt" for d in ("gpu2", "gpu")]

ACTIONS = {"manger": "manger", "boire": "boire", "telephoner": "téléphoner",
           "ecran_telephone": "regarder son téléphone", "fumer": "fumer", "lire": "lire",
           "brosser_dents": "se brosser les dents", "autre": "autre chose"}
PHONE = "telephone"  # appel ou ecran, quand on ne peut pas dire lequel (souvent de loin)
ACTIONS_CAMERA = {**{k: v for k, v in ACTIONS.items() if k not in ("telephoner", "ecran_telephone")},
                  PHONE: "utiliser son téléphone"}
NAMES = {**ACTIONS, **ACTIONS_CAMERA}
OTHER = "autre"
UNSURE = "incertain"

CLIP_LEN = 16        # images par extrait, comme a l'entrainement de MViT
CLIP_FPS = 7.5       # 16 images a 7,5 images/s = 2,1 s
SIZE = 224
MAX_SIDE = 960       # videos de pres et video annotee : images plus grandes reduites (vitesse, memoire)
STRICT = 0.8         # mode strict : moins de fausses alertes, plus de « incertain »
CAMERA_SIDE = 1920   # analyse : pleine resolution, sinon les personnes eloignees sont manquees
CAMERA_THRESHOLD = 0.5
PHONE_THRESHOLD = 0.75  # plus severe : de loin, une personne debout ressemble a quelqu'un au telephone
YOLOX_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"  # Apache 2.0, 36 Mo
YOLOX_SHA = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
YOLOX_SIDE = 1280
YOLOX_SCORE = 0.2    # bas : suit les personnes assises ou cachees ; seul, ne suffit pas a creer une personne
PERSON_SCORE = 0.5   # une personne n'existe que si le detecteur en a ete sur au moins une fois (reflets, panneaux...)
MIN_SEEN = 4         # et si elle a ete vue au moins 4 fois (~2 s) ; moins dans une video tres courte
RELINK = 4.0         # secondes : une personne disparue puis revenue tout pres, habillee pareil, garde son numero
SAME_LOOK = 0.8      # ressemblance des couleurs exigee pour cela (0 a 1)
SPLIT = 0.8          # part exigee pour preciser « telephoner » ou « regarder son telephone »
BUDGET = 4           # jusqu'a 4 personnes, chacune est jugee chaque seconde ; au-dela, toutes les 2 s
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


def near(a, b):
    """Ressemblance de 0 a 1 entre deux boites, meme disjointes : une personne qui marche, vue de loin,
    peut quitter son ancien cadre entre deux detections. 0 si trop loin ou de taille trop differente."""
    ha, hb = a[3] - a[1], b[3] - b[1]
    if min(ha, hb) < 0.6 * max(ha, hb):
        return 0.0
    d = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
    return max(0.0, 1 - d / (0.8 * max(ha, hb)))


class YoloX:
    """Detecteur de personnes : YOLOX-s execute par OpenCV, sans autre bibliotheque."""

    def __init__(self, path=None):
        if path is None:
            path = pathlib.Path(torch.hub.get_dir()) / "checkpoints/yolox_s.onnx"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(YOLOX_URL, str(path), hash_prefix=YOLOX_SHA, progress=False)
        self.net = cv2.dnn.readNetFromONNX(str(path))

    def __call__(self, img, min_score=YOLOX_SCORE):
        """Image RGB -> boites des personnes (N, 4), en pixels de l'image, et confiances (N,)."""
        k = min(1, YOLOX_SIDE / max(img.shape[:2]))
        small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
        h, w = small.shape[:2]
        x = np.full((-(-h // 32) * 32, -(-w // 32) * 32, 3), 114, np.float32)
        x[:h, :w] = small[:, :, ::-1]                # YOLOX attend du BGR de 0 a 255
        self.net.setInput(x.transpose(2, 0, 1)[None])
        b, score = yolox_people(self.net.forward()[0], x.shape[:2], min_score)
        return b / k, score


def yolox_people(out, shape, min_score, overlap=0.65):
    """Sortie brute de YOLOX -> boites et confiances des personnes, sans doublons."""
    grid, step = [], []
    for s in (8, 16, 32):
        y, x = np.mgrid[:shape[0] // s, :shape[1] // s]
        grid.append(np.c_[x.ravel(), y.ravel()])
        step.append(np.full((x.size, 1), s))
    score = out[:, 4] * out[:, 5]                    # classe 0 : personne
    ok = score > min_score
    grid, step, out, score = np.concatenate(grid)[ok], np.concatenate(step)[ok], out[ok], score[ok]
    if not len(out):
        return np.zeros((0, 4)), np.zeros(0)
    size = np.exp(out[:, 2:4]) * step
    a = (out[:, :2] + grid) * step - size / 2
    keep = cv2.dnn.NMSBoxes(np.c_[a, size].tolist(), score.tolist(), min_score, overlap)
    keep = np.array(keep, int).ravel()
    return np.c_[a, a + size][keep], score[keep]


@dataclass
class Track:
    id: int
    boxes: dict = field(default_factory=dict)   # numero d'image -> boite (x1, y1, x2, y2)
    tail: int = DET_EVERY                       # images gardees apres la derniere detection

    @property
    def last(self):
        return max(self.boxes)

    def box_at(self, f):
        """Boite a l'image f, interpolee entre deux detections ; None hors de la piste."""
        ks = sorted(self.boxes)
        if f < ks[0] or f > ks[-1] + self.tail:
            return None
        i = bisect.bisect_right(ks, f)
        if i < len(ks) and ks[i] - ks[i - 1] > 3 * self.tail and f > ks[i - 1] + self.tail:
            return None                                      # personne cachee un moment
        return np.array([np.interp(f, ks, [self.boxes[k][i] for k in ks]) for i in range(4)])


class Tracker:
    """Suivi simple : chaque detection prolonge la piste qui la recouvre le mieux, sinon la plus proche."""

    def __init__(self, min_iou=0.3, every=DET_EVERY):
        self.min_iou, self.every, self.max_gap, self.tracks = min_iou, every, 3 * every, []

    def update(self, f, boxes):
        live = [t for t in self.tracks if f - t.last <= self.max_gap]
        ti, bj = set(), set()
        for score, low in ((iou, self.min_iou), (near, 0.01)):
            pairs = sorted(((score(t.boxes[t.last], b), i, j) for i, t in enumerate(live) if i not in ti
                            for j, b in enumerate(boxes) if j not in bj), reverse=True)
            for v, i, j in pairs:
                if v < low:
                    break
                if i not in ti and j not in bj:
                    live[i].boxes[f] = np.asarray(boxes[j], float)
                    ti.add(i), bj.add(j)
        for j, b in enumerate(boxes):
            if j not in bj:
                self.tracks.append(Track(len(self.tracks) + 1, {f: np.asarray(b, float)}, self.every))


def look(img, box):
    """Couleurs des vetements (histogramme), pour reconnaitre une personne d'un instant a l'autre dans la meme video.
    Ne sert que pendant l'analyse : rien n'est enregistre."""
    w, h = box[2] - box[0], box[3] - box[1]
    x1, x2, y1, y2 = (max(0, int(v)) for v in (box[0] + 0.2 * w, box[2] - 0.2 * w, box[1] + 0.05 * h, box[1] + 0.65 * h))
    c = img[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]
    if not c.size:
        return np.zeros(136, np.float32)
    c = cv2.cvtColor(cv2.resize(c, (32, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)
    v = np.r_[cv2.calcHist([c], [0, 1], None, [16, 6], [0, 180, 0, 256]).ravel(),
              cv2.calcHist([c], [2], None, [40], [0, 256]).ravel()]
    return v / v.sum()


def same_look(a, b):
    return float(np.sqrt(a * b).sum())


@dataclass
class Person(Track):
    scores: list = field(default_factory=list)
    looks: list = field(default_factory=list)


class PeopleTracker:
    """Suivi de l'analyse : position et couleurs. Une detection peu sure prolonge une personne, sans jamais en creer."""

    def __init__(self, every=DET_EVERY):
        self.every, self.max_gap, self.tracks = every, 3 * every, []

    def update(self, f, boxes, scores, looks):
        live = [t for t in self.tracks if f - t.last <= self.max_gap]
        ti, bj = set(), set()
        for score, low, alike in ((iou, 0.3, 0.0), (near, 0.01, 0.6)):
            pairs = []
            for (i, t), (j, b) in itertools.product(enumerate(live), enumerate(boxes)):
                v = score(t.boxes[t.last], b) if i not in ti and j not in bj else 0
                if v >= low:
                    s = same_look(np.mean(t.looks[-5:], 0), looks[j])
                    if s >= alike:
                        pairs.append((v + 0.5 * s, i, j))
            for _, i, j in sorted(pairs, reverse=True):
                if i not in ti and j not in bj:
                    self.see(live[i], f, boxes[j], scores[j], looks[j])
                    ti.add(i), bj.add(j)
        for j, b in enumerate(boxes):
            if j not in bj and scores[j] >= PERSON_SCORE:
                self.tracks.append(Person(len(self.tracks) + 1, tail=self.every))
                self.see(self.tracks[-1], f, b, scores[j], looks[j])

    @staticmethod
    def see(t, f, box, score, colors):
        t.boxes[f] = np.asarray(box, float)
        t.scores.append(float(score)), t.looks.append(colors)

    def finish(self, frames):
        """Reunit les morceaux d'une meme personne, retire les apparitions trop breves et renumerote.
        Renvoie {ancien numero: nouveau numero} pour les personnes gardees."""
        become = {t.id: t for t in self.tracks}
        while True:
            best = None
            for a, b in itertools.permutations(self.tracks, 2):
                if not 0 < min(b.boxes) - a.last <= RELINK * CLIP_FPS:
                    continue
                x, y = a.boxes[a.last], b.boxes[min(b.boxes)]
                hx, hy = x[3] - x[1], y[3] - y[1]
                far = np.hypot((x[0] + x[2] - y[0] - y[2]) / 2, (x[1] + x[3] - y[1] - y[3]) / 2) / max(hx, hy)
                s = same_look(np.mean(a.looks, 0), np.mean(b.looks, 0))
                if far <= 1.5 and s >= SAME_LOOK and min(hx, hy) > 0.4 * max(hx, hy):
                    if best is None or s - 0.2 * far > best[0]:
                        best = s - 0.2 * far, a, b
            if best is None:
                break
            _, a, b = best
            a.boxes.update(b.boxes)
            a.scores += b.scores
            a.looks += b.looks
            self.tracks.remove(b)
            become = {k: a if t is b else t for k, t in become.items()}
        least = min(MIN_SEEN, max(1, frames // (2 * self.every)))
        self.tracks = sorted((t for t in self.tracks if len(t.boxes) >= least), key=lambda t: (min(t.boxes), t.id))
        kept = {id(t) for t in self.tracks}
        for i, t in enumerate(self.tracks, 1):
            t.id = i
        return {k: t.id for k, t in become.items() if id(t) in kept}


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


def upper(box):
    """Haut du corps d'une personne debout ; boite inchangee sinon."""
    b = np.array(box, float)
    if b[3] - b[1] >= 1.5 * (b[2] - b[0]):
        b[3] = b[1] + (b[3] - b[1]) * 0.55
    return b


def close_up(box):
    """Gros plan carre sur le visage et les mains : haut de la personne, un peu plus large si elle est assise."""
    x1, y1, x2, y2 = box
    h = y2 - y1
    side = h * (0.42 if h >= 1.5 * (x2 - x1) else 0.62)
    mid = (x1 + x2) / 2
    return np.array([mid - side / 2, y1, mid + side / 2, y1 + side])


VIEWS = {"corps": lambda box: box, "haut": upper, "gros_plan": close_up}      # cadrages possibles d'un modele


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
def load_head(path):
    z = np.load(path)
    return z["W"], z["b"], [str(c) for c in z["classes"]], float(z["seuil"])


class ActionModel:
    """tuned : MViT reentraine en entier. Jamais charge avec head=None, car les scripts
    d'entrainement des couches lineaires partent du MViT d'origine."""

    def __init__(self, head=HEAD_FILE, device=None, tuned=None, close=None):
        from torchvision.models.detection import (FasterRCNN_MobileNet_V3_Large_320_FPN_Weights as DW,
                                                  fasterrcnn_mobilenet_v3_large_320_fpn)
        from torchvision.models.video import MViT_V2_S_Weights as VW, mvit_v2_s
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = mvit_v2_s(weights=VW.DEFAULT, progress=False)
        self.net.head = torch.nn.Identity()
        self.phone_threshold, self.view = PHONE_THRESHOLD, "haut"
        # troisieme modele (image large et gros plan) et modele gros plan reunis, si les deux fichiers sont la
        self.together = head is not None and not tuned and not close and THIRD_FILE.exists() and CLOSE_FILE.exists()
        if self.together:
            tuned, close = THIRD_FILE, CLOSE_FILE
        tuned = tuned or next((f for f in TUNED_FILES if f.exists()), None)
        self.tuned = head is not None and tuned is not None
        last = self.load_tuned(tuned) if self.tuned else None
        self.net.eval().to(self.device)
        self.det = fasterrcnn_mobilenet_v3_large_320_fpn(weights=DW.DEFAULT, progress=False)
        self.det.eval().to(self.device)
        self.det_fine = None      # charge seulement en mode camera
        self.head = None
        if head is not None:
            self.head = load_head(head)
        self.head_camera = load_head(CAMERA_HEAD_FILE) if CAMERA_HEAD_FILE.exists() else None
        if self.tuned:
            self.head = (*last, self.head[3])
            self.head_camera = (*last, CAMERA_THRESHOLD)
        self.close = None
        if self.tuned and close:           # jamais d'office : gain non confirme sur videos entieres (docs/ACTIONS.md)
            self.load_close(close)
        if self.together:
            self.view, self.phone_threshold = "corps", TOGETHER_PHONE

    def load_close(self, path):
        """Deuxieme modele, reuni au premier pour le telephone seulement (voir add_close)."""
        from torchvision.models.video import mvit_v2_s
        z = torch.load(path, map_location="cpu", weights_only=True)
        assert list(z["classes"]) == list(self.head_camera[2]) and z["seuil_reunis"]
        self.close = mvit_v2_s(weights=None)
        self.close.head = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(768, len(z["classes"])))
        self.close.load_state_dict(z["etat"])
        self.close.eval().to(self.device)
        self.phone_threshold = z["seuil_reunis"]

    @torch.inference_mode()
    def classify_close(self, clips, batch=4):
        return np.concatenate([self.close(self.to_net(clips[i:i + batch])).float().softmax(1).cpu().numpy()
                               for i in range(0, len(clips), batch)])

    def to_net(self, clips):
        x = torch.from_numpy(np.stack(clips)).to(self.device)
        return (x.permute(0, 4, 1, 2, 3).float() / 255 - 0.45) / 0.225

    def load_tuned(self, path):
        """Charge le MViT reentraine et son seuil du telephone ; renvoie sa derniere couche (W, b, classes)."""
        z = torch.load(path, map_location="cpu", weights_only=True)
        self.phone_threshold = z.get("seuil_telephone", PHONE_THRESHOLD)
        self.view = z.get("cadrage", "haut")
        state = dict(z["etat"])
        W, b = (state.pop(f"head.1.{k}").float().numpy() for k in ("weight", "bias"))
        self.net.load_state_dict(state)
        return W, b, list(z["classes"])

    def fine_detector(self):
        if self.det_fine is None:
            self.det_fine = YoloX()
        return self.det_fine

    @torch.inference_mode()
    def people(self, img, min_score=0.6, min_height=MIN_HEIGHT, camera=False):
        if camera:
            return [b for b in self.fine_detector()(img)[0] if b[3] - b[1] >= min_height]
        x = torch.from_numpy(img).to(self.device).permute(2, 0, 1).float() / 255
        r = self.det([x])[0]
        ok = (r["labels"] == 1) & (r["scores"] >= min_score)
        b = r["boxes"][ok].cpu().numpy()
        return [x for x in b if x[3] - x[1] >= min_height]

    def detect(self, img):
        """Boites et confiances des personnes assez grandes pour etre jugees."""
        b, score = self.fine_detector()(img)
        ok = b[:, 3] - b[:, 1] >= MIN_HEIGHT
        return b[ok], score[ok]

    @torch.inference_mode()
    def embed(self, clips, batch=4):
        """Extraits uint8 (N, 16, 224, 224, 3) -> description (N, 768)."""
        out = []
        for i in range(0, len(clips), batch):
            out.append(self.net(self.to_net(clips[i:i + batch])).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), np.float32)

    def classify(self, emb, camera=False):
        W, b, classes, _ = self.head_camera if camera else self.head
        z = (emb if self.tuned else normalize(emb)) @ W.T + b
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)


def normalize(emb):
    return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)


def add_close(p, q, classes):
    """Reunit les avis p (premier modele) et q (gros plan) : moyenne geometrique pour le telephone seulement.
    Le gros plan voit moins bien les livres et les autres actions : la, seul le premier modele compte."""
    return add_phone(p, [p, q], classes)


def add_phone(p, experts, classes):
    """Telephone : moyenne geometrique des avis de experts. Tout le reste : proportions de p."""
    p = np.asarray(p, float)
    both = np.exp(np.mean([np.log(np.asarray(e, float) + 1e-3) for e in experts], 0))
    both /= both.sum(1, keepdims=True)
    two = [classes.index(c) for c in ("telephoner", "ecran_telephone")]
    rest = [i for i in range(len(classes)) if i not in two]
    out = both.copy()
    out[:, rest] = p[:, rest] * (1 - both[:, two].sum(1, keepdims=True)) / np.maximum(p[:, rest].sum(1, keepdims=True), 1e-9)
    return out


def merge_phone(p, classes):
    """Reunit « telephoner » et « ecran_telephone » en une seule classe PHONE."""
    p = np.asarray(p)
    two = [classes.index(c) for c in ("telephoner", "ecran_telephone")]
    keep = [i for i in range(len(classes)) if i not in two]
    return np.c_[p[:, keep], p[:, two].sum(1)], [classes[i] for i in keep] + [PHONE]


def decide(p, classes, threshold, phone=PHONE_THRESHOLD):
    """Classe retenue, ou « incertain » sous le seuil."""
    i = int(np.argmax(p))
    if classes[i] == PHONE:
        threshold = max(threshold, phone)
    return classes[i] if p[i] >= threshold else UNSURE


def name_action(p, classes, strict=False, phone=PHONE_THRESHOLD, on=None):
    """(action, confiance) : les deux usages du telephone comptent ensemble, puis on precise lequel si c'est net.
    on : au telephone ou non, si c'est deja decide par phone_moments."""
    q, names = merge_phone([p], classes)
    lab = decide(q[0], names, STRICT if strict else CAMERA_THRESHOLD, phone)
    if on is not None and (on or lab == PHONE):
        lab = PHONE if on else UNSURE
    if lab == PHONE:
        two = {c: p[classes.index(c)] for c in ("telephoner", "ecran_telephone")}
        c = max(two, key=two.get)
        if two[c] >= SPLIT * sum(two.values()):
            lab = c
        return lab, float(q[0, names.index(PHONE)])
    return lab, float(q[0].max())


def phone_moments(p, threshold=PHONE_THRESHOLD):
    """Extraits ou une personne est au telephone (N booleens). p : probabilites lissees de ses extraits, dans l'ordre.

    Un usage du telephone dure : une fois le seuil atteint, la moitie du seuil suffit a prolonger, avant comme
    apres. Personne n'est donc signale par cette seule regle."""
    p = np.asarray(p, float)
    on = p >= threshold
    for order, back in ((range(1, len(p)), 1), (range(len(p) - 2, -1, -1), -1)):
        for i in order:
            on[i] |= on[i - back] and p[i] >= threshold / 2
    return on


def name_rows(ps, classes, strict=False, phone=PHONE_THRESHOLD):
    """[(action, confiance)] des extraits d'une personne, a partir de leurs probabilites lissees."""
    on = [None] * len(ps) if strict else phone_moments(merge_phone(ps, classes)[0][:, -1], phone)
    return [name_action(p, classes, strict, phone, o) for p, o in zip(ps, on)]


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
def judge(model, frames, boxes):
    """Probabilites (N, classes) de N personnes sur les memes images ; boxes : personnes entieres."""
    view = VIEWS[getattr(model, "view", "haut")] if model.tuned else VIEWS["corps"]
    ps = model.classify(model.embed([crop_clip(frames, view(b)) for b in boxes]), camera=True)
    if getattr(model, "together", False):      # l'image large juge tout, sauf le telephone : deux avis en gros plan
        classes = model.head_camera[2]
        see = np.flatnonzero(merge_phone(ps, classes)[0][:, -1] >= TOGETHER_FROM)
        if len(see):
            near = [crop_clip(frames, close_up(boxes[i])) for i in see]
            ps[see] = add_phone(ps[see], [model.classify(model.embed(near), camera=True), model.classify_close(near)], classes)
        return ps
    if getattr(model, "close", None) is not None:
        classes = model.head_camera[2]
        see = np.flatnonzero(merge_phone(ps, classes)[0][:, -1] >= CLOSE_FROM)
        if len(see):
            q = model.classify_close([crop_clip(frames, close_up(boxes[i])) for i in see])
            ps[see] = add_close(ps[see], q, classes)
    return ps


def analyse(path, model, progress=None, strict=False):
    """Suit chaque personne et reconnait son action. Aucun reglage : les personnes proches et eloignees sont
    traitees de la meme facon, et la cadence s'adapte au nombre de personnes (voir BUDGET).

    Renvoie {"pistes": {id: [(debut, fin, action, confiance)]}, "suivi": PeopleTracker, "duree": s,
    "taille": (hauteur, largeur) de l'image ou sont donnees les boites}."""
    hop = round(CLIP_FPS)
    tracker, buf, found, last, f, last_t = PeopleTracker(), [], {}, {}, -1, 0.0

    def run(end):
        start = end - len(buf) + 1
        todo = []
        for t in tracker.tracks:
            bs = [b for b in (t.box_at(k) for k in range(start, end + 1)) if b is not None]
            if len(bs) >= CLIP_LEN // 2:
                bs = np.array(bs)
                box = np.r_[bs[:, :2].min(0), bs[:, 2:].max(0)]
                todo.append((np.median(bs[:, 3] - bs[:, 1]), t.id, box))
        # d'abord les personnes jugees il y a le plus longtemps (ou jamais), puis les plus grandes
        todo = sorted(todo, key=lambda r: (last.get(r[1], -1), -r[0]))[:max(BUDGET, -(-len(todo) // 2))]
        last.update((r[1], end) for r in todo)
        frames = buf + [buf[-1]] * (CLIP_LEN - len(buf))
        ps = getattr(model, "judge", partial(judge, model))(frames, [b for _, _, b in todo]) if todo else []
        for (_, tid, _), p in zip(todo, ps):
            found.setdefault(tid, []).append((start / CLIP_FPS, (end + 1) / CLIP_FPS, p))

    for f, (last_t, img) in enumerate(iter_frames(path, max_side=CAMERA_SIDE)):
        if f % DET_EVERY == 0:
            boxes, scores = model.detect(img)
            tracker.update(f, boxes, scores, [look(img, b) for b in boxes])
        buf = (buf + [img])[-CLIP_LEN:]
        if f >= CLIP_LEN - 1 and (f - CLIP_LEN + 1) % hop == 0:
            run(f)
            if progress:
                progress(last_t)
    if f < 0:
        raise ValueError(f"video vide : {path}")
    if f < CLIP_LEN - 1:
        run(f)

    rows_of = {}
    for old, new in tracker.finish(f + 1).items():
        rows_of.setdefault(new, []).extend(found.get(old, []))
    classes, tracks, probs, raw = model.head_camera[2], {}, {}, {}
    for tid, rows in sorted(rows_of.items()):
        if not rows:
            continue
        rows.sort(key=lambda r: r[0])
        ps, out = smooth([r[2] for r in rows]), []
        mids = [(a + b) / 2 for a, b, _ in rows]
        raw[tid] = np.array([r[2] for r in rows])
        probs[tid], names = ps, name_rows(ps, classes, strict, model.phone_threshold)
        for i, (a, b, _) in enumerate(rows):
            # chaque extrait compte jusqu'a mi-chemin du suivant de la meme personne
            lo = a if i == 0 else (mids[i - 1] + mids[i]) / 2
            hi = b if i + 1 == len(rows) else (mids[i] + mids[i + 1]) / 2
            out.append((lo, hi, *names[i]))
        tracks[tid] = out
    return {"pistes": tracks, "suivi": tracker, "duree": (f + 1) / CLIP_FPS,
            "taille": img.shape[:2], "probas": probs, "brutes": raw}

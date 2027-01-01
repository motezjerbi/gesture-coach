"""Reentraine MViT v2 en entier (carte graphique) : actions de pres et par cameras fixes.

    python scripts/train_gpu.py --travail /tmp/gpu --sortie /kaggle/working

Prevu pour Kaggle (voir scripts/kaggle_gpu.py). Etapes : preparer les extraits, entrainer, choisir le cadrage et le
seuil du telephone sur des moments de reglage, puis mesurer une seule fois sur des cameras et des jours jamais vus.
Le nombre de passages est fixe d'avance : le test ne sert a aucun choix.
Ecrit mvit_actions.pt (~70 Mo) et resultats.txt.

Avec --gros-plan : entraine un deuxieme modele qui ne voit que le visage et les mains, puis le mesure seul et reuni
avec le premier (--premier : dossier ou chercher son mvit_actions.pt). Ecrit mvit_gros_plan.pt.

Avec --professeur (et --plus) : memes extraits, mais V-JEPA 2 ViT-L (Meta, licence MIT, 300 millions de parametres,
deja entraine a reconnaitre des gestes avec des objets). Trop lent pour un PC : il ne sert qu'a instruire un petit
modele ensuite. Ecrit professeur.pt, et extraits.tar pour ne pas tout preparer une deuxieme fois.

Avec --eleve : le petit modele (--premier : dossier ou chercher celui de depart) apprend a donner les memes reponses que
le professeur, sur les memes images melangees au hasard, et sur des passants en plus que personne n'a annotes.
Ecrit mvit_actions.pt, comme un entrainement normal.
"""
import argparse, collections, json, os, pathlib, shutil, subprocess, sys, tarfile, time, zlib
from concurrent.futures import ThreadPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import torch
from src import actions as A
from scripts import train_actions as TA, train_camera as TC

# {partie: (extraits par action, moments par action, scenes de passants)}
PLAN = {"appr": ({"telephoner": 1100, "ecran_telephone": 2600, "lire": 650, "autre": 2200},
                 {"telephoner": 10, "ecran_telephone": 2, "lire": 12}, 2000),
        "reglage": ({"telephoner": 120, "ecran_telephone": 150, "lire": 40, "autre": 150},
                    {"telephoner": 4, "ecran_telephone": 3, "lire": 4}, 400),
        "test": ({"telephoner": 150, "ecran_telephone": 250, "lire": 150, "autre": 200},
                 {"telephoner": 4, "lire": 6}, 400)}
# Version allegee pour Google Colab, plus lent : meme reglage et meme test pour les actions, moins d'apprentissage
LIGHT = {"appr": ({**PLAN["appr"][0], "ecran_telephone": 1800, "autre": 1300}, PLAN["appr"][1], 900),
         "reglage": (*PLAN["reglage"][:2], 200), "test": (*PLAN["test"][:2], 300)}
SIDE = 288               # cote des extraits gardes : plus que 224, pour zoomer sur le haut du corps
MARGIN = 1.35            # marge gardee autour de la personne, pour decaler le cadre au hasard
# Test : cameras ET jours jamais vus. Un meme moment est filme par plusieurs cameras, donc separer
# seulement les cameras laisserait les memes scenes des deux cotes.
TEST_CAMS = {"G421", "G419", "G505", "G329", "G341", "G506", "G423", "G509", "G328"}
TEST_DAYS = {"2018-03-05", "2018-03-07"}
# Reglage (cadrage, seuil du telephone) : ces cameras a d'autres jours, pendant des heures retirees de l'apprentissage.
VAL_HOURS = {"2018-03-11.11", "2018-03-11.14", "2018-03-13.17"}
FALSE_ALARMS = 0.05      # fausses alertes « telephone » acceptees sur le reglage
CLASSES = list(A.ACTIONS)
MEAN, STD = 0.45, 0.225


def part(video):
    """« appr », « reglage », « test » ou None (video ecartee pour qu'aucun moment ne soit partage)."""
    cam, day, hour = video.split(".")[-1] in TEST_CAMS, video[:10] in TEST_DAYS, video[:13] in VAL_HOURS
    if cam:
        return "test" if day else "reglage" if hour else None
    return None if day or hour else "appr"


# ---------------- extraits sur disque ----------------
def store(path, fr, box, side=2 * SIDE):
    """16 images JPEG autour de la personne, et sa boite dans ces images."""
    x1, y1, x2, y2 = A.square(box, fr[0].shape, MARGIN)
    s = min(1.0, side / max(x2 - x1, y2 - y1))
    jpg = []
    for f in fr:
        c = f[y1:y2, x1:x2]
        if s < 1:
            c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        jpg.append(cv2.imencode(".jpg", cv2.cvtColor(c, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
    b = (np.asarray(box, float) - [x1, y1, x1, y1]) * s
    np.savez(path, box=b, n=np.array([len(j) for j in jpg]), data=np.concatenate(jpg))


def load(path):
    z = np.load(path)
    cut = np.r_[0, np.cumsum(z["n"])]
    d = z["data"]
    return [cv2.cvtColor(cv2.imdecode(d[a:b], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            for a, b in zip(cut[:-1], cut[1:])], z["box"]


def copy(src, dst):
    """Copie puis renomme : une coupure ne laisse jamais un fichier incomplet sous son vrai nom."""
    part_ = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, part_)
    os.replace(part_, dst)


class Journal:
    """Extraits deja faits. Avec un dossier `save` (Google Drive), les garde par lots et les relit apres une coupure."""

    def __init__(self, work, save=None, size=500):
        self.work, self.save, self.size = work, save, size
        self.rows, self.done, self.new, self.lots = [], set(), {}, 0
        if save is None:
            return
        save.mkdir(parents=True, exist_ok=True)
        for t in sorted(save.glob("lot_*.tar")):
            with tarfile.open(t) as f:
                f.extractall(work / "clips", filter="data")
            for key, rows in json.loads((work / "clips/lot.json").read_text()).items():
                self.done.add(key)
                self.rows += rows
            self.lots += 1
        if self.lots:
            print(f"{len(self.done)} etapes deja faites, relues de la sauvegarde", flush=True)

    def add(self, key, rows):
        self.done.add(key)
        self.rows += rows
        if self.save:
            self.new[key] = rows
            if len(self.new) >= self.size:
                self.flush()

    def flush(self):
        if not self.new:
            return
        note, tar = self.work / "lot.json", self.work / "lot.tar"
        note.write_text(json.dumps(self.new))
        with tarfile.open(tar, "w") as f:
            f.add(note, "lot.json")
            for rows in self.new.values():
                for r in rows:
                    f.add(self.work / "clips" / r["f"], r["f"])
        copy(tar, self.save / f"lot_{self.lots:03d}.tar")
        tar.unlink()
        self.lots, self.new = self.lots + 1, {}


def prepare(work, plan=PLAN, save=None, side=2 * SIDE, more=False):
    """Remplit work/clips et work/index.json. Reprend la ou il s'etait arrete."""
    clips, meva, close = work / "clips", work / "meva", work / "pres"
    clips.mkdir(parents=True, exist_ok=True)
    log = Journal(work, save)
    J, S = [], []
    for k, (name, (want, moments, total)) in enumerate(plan.items()):
        d = meva / name
        kept = save and save / f"selection_{name}.json"
        if kept and kept.exists():                             # evite de relire 4 Go d'annotations
            d.mkdir(parents=True, exist_ok=True)
            for f, t in json.loads(kept.read_text()).items():
                (d / f).write_text(t)
        if not (d / "scenes.json").exists():
            TC.prepare(d, want, total, moments=moments, keep=lambda v: part(v) == name,
                       repo=meva / "repo", seed=10 * k, times=4)
        if kept and not kept.exists():
            tmp = work / kept.name
            tmp.write_text(json.dumps({f: (d / f).read_text() for f in ("extraits.json", "scenes.json")}))
            copy(tmp, kept)
        J += [dict(j, part=name) for j in json.loads((d / "extraits.json").read_text())]
        S += [dict(j, part=name) for j in json.loads((d / "scenes.json").read_text())]
    assert all(part(j["video"]) == j["part"] for j in J + S)
    TA.download(close)
    det = A.ActionModel(head=None)
    t0 = time.time()

    def row(p, j, label, kind):
        return dict(f=p.name, label=label, cam=j["cam"], slot=j["video"][:16], start=j["start"], kind=kind, part=j["part"])

    def positive(k):
        p = clips / f"m{k:05d}.npz"
        if not p.exists():
            fr = TC.frames(J[k])
            if fr is None:
                return k, []
            b = np.array([x for x in J[k]["boxes"] if x], float)
            store(p, fr, np.r_[b[:, :2].min(0), b[:, 2:].max(0)], side)
        return k, [row(p, J[k], J[k]["label"], "camera")]

    with ThreadPoolExecutor(8) as ex:
        todo = [k for k in range(len(J)) if f"m{k}" not in log.done]
        for a in range(0, len(todo), 200):
            print(f"cameras {a}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
            for k, r in ex.map(positive, todo[a:a + 200]):
                log.add(f"m{k}", r)
        todo = [k for k in range(len(S)) if f"p{k}" not in log.done]
        for a in range(0, len(todo), 16):
            if a % 160 == 0:
                print(f"passants {a}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
            for k, fr in zip(todo[a:a + 16], ex.map(TC.frames, [S[k] for k in todo[a:a + 16]])):
                bx = [] if fr is None else TC.find_bystanders(fr, S[k]["exclure"], det, np.random.default_rng(k))
                rows = []
                for i, b in enumerate(bx):
                    p = clips / f"p{k:05d}_{i}.npz"
                    store(p, fr, b, side)
                    rows.append(row(p, S[k], A.OTHER, "passant"))
                log.add(f"p{k}", rows)
    val = {q.stem.split("__", 1)[1][:11] for q in (close / "val").glob("*/*.mp4")}
    for i, q in enumerate(sorted(close.glob("*/*/*.mp4"))):
        split, label, vid = q.parts[-3], q.parts[-2], q.stem.split("__", 1)[1][:11]
        key = f"k{split}/{label}/{q.stem}"
        if i % 200 == 0:
            print(f"pres {i} ({time.time() - t0:.0f} s)", flush=True)
        if key in log.done or (split == "train" and vid in val):
            continue
        r, rows = TA.middle_clip(q, det), []
        if r is not None:
            p = clips / f"k_{split}_{label}_{q.stem}.npz"
            store(p, r[0], r[1], side)
            rows.append(dict(f=p.name, label=label, cam="-", slot="-", kind="pres_" + split,
                             part="test" if split == "val" else "appr"))
        log.add(key, rows)
    if more:
        prepare_more(work, log, det, side, val, {q.stem.split("__", 1)[1][:11] for q in (close / "train").glob("*/*.mp4")})
    log.flush() if save else None
    (work / "index.json").write_text(json.dumps(log.rows))
    for k in plan:
        print(k, collections.Counter((r["kind"], r["label"]) for r in log.rows if r["part"] == k), flush=True)


def held_out(vid):
    """Une video de pres sur douze sert au reglage, toujours la meme."""
    return zlib.crc32(vid.encode()) % 12 == 0


def prepare_more(work, log, det, side, test, already):
    """Ajoute les videos de TA.MORE : apprentissage, plus un reglage de pres et un petit test de tasses."""
    root, clips, t0 = work / "pres_plus", work / "clips", time.time()
    TA.download_more(root)
    seen, cups = TA.seen_by_mvit(), {q.stem.split("__", 1)[1][:11] for q in (root / "val").glob("*/*.mp4")}
    todo = []
    for q in sorted(root.glob("*/*/*.mp4")):
        vid, label = q.stem.split("__", 1)[1][:11], q.parts[-2]
        if q.parts[-3] == "val":
            todo.append((q, label, "tasse_val", "test"))
        elif vid in test or vid in already or vid in cups:
            continue                                       # jamais une video de test, et pas deux fois la meme
        elif held_out(vid):
            if vid not in seen:
                todo.append((q, label, "pres_reglage", "reglage"))
        else:
            todo.append((q, label, "pres_plus", "appr"))
    with ThreadPoolExecutor(4) as ex:
        for a in range(0, len(todo), 16):
            if a % 480 == 0:
                print(f"pres, en plus {a}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
            lot = todo[a:a + 16]
            for (q, label, kind, p), fr in zip(lot, ex.map(lambda x: safe_frames(x[0]), lot)):
                name = f"q_{q.parts[-3]}_{label}_{q.stem}.npz"
                rows = []
                if fr:
                    fr, box, found = TA.largest_person(fr, det)
                    if found:
                        store(clips / name, fr, box, side)
                        rows.append(dict(f=name, label=label, cam="-", slot="-", kind=kind, part=p))
                log.add(f"q{q.parts[-3]}/{label}/{q.stem}", rows)
                q.unlink()


def safe_frames(path):
    try:
        return TA.middle_frames(path)
    except Exception:                                      # une video abimee ne doit pas tout arreter
        return None


# ---------------- donnees ----------------
VIEWS = A.VIEWS


def zoom(box, k):
    """Boite de meme centre, k fois plus grande."""
    c, d = (box[:2] + box[2:]) / 2, (box[2:] - box[:2]) / 2 * k
    return np.r_[c - d, c + d]


def together(P, Q):
    """Avis de deux modeles reunis : moyenne geometrique, a poids egal (rien a regler)."""
    z = np.sqrt((np.asarray(P) + 1e-3) * (np.asarray(Q) + 1e-3))
    return z / z.sum(1, keepdims=True)


class Clips(torch.utils.data.Dataset):
    def __init__(self, root, rows, view=None):
        self.root, self.rows, self.view = root, rows, view      # view None ou « +... » : augmentation

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        fr, box = load(self.root / r["f"])
        if self.view in (None, "+gros_plan", "+varie"):
            g = np.random.default_rng(torch.randint(2 ** 31, (1,)).item())
            if g.random() < {"+gros_plan": 0.85, "+varie": 0.3}.get(self.view, 0):
                box = A.close_up(box)
                box = zoom(box, g.uniform(0.8, 1.3))
            elif g.random() < 0.5 or self.view == "+gros_plan":
                box = A.upper(box)
                box[3] += (box[3] - box[1]) * g.uniform(-0.2, 0.2)      # plus ou moins de buste
            w, h = box[2] - box[0], box[3] - box[1]
            box = box + g.uniform(-0.08, 0.08, 4) * [w, h, w, h]
            low = int(g.integers(45, 130)) if r["kind"].startswith("pres") and g.random() < 0.5 else None
            x = A.crop_clip(fr, box, low)
            if g.random() < 0.5:
                x = x[:, :, ::-1]
            x = np.clip(x.astype(np.float32) * g.uniform(0.75, 1.25) + g.uniform(-20, 20), 0, 255)
            if g.random() < 0.15:
                x = np.repeat(x.mean(-1, keepdims=True), 3, -1)
            x = x.astype(np.uint8)
        else:
            x = A.crop_clip(fr, VIEWS[self.view](box))
        return torch.from_numpy(np.ascontiguousarray(x)), CLASSES.index(r["label"])


def to_net(x, dev):
    return (x.to(dev, non_blocking=True).permute(0, 4, 1, 2, 3).float() / 255 - MEAN) / STD


# ---------------- entrainement ----------------
def build(path=0.3, drop=0.5):
    from torchvision.models.video import MViT_V2_S_Weights as W, mvit_v2_s
    net = mvit_v2_s(weights=W.DEFAULT, progress=False, stochastic_depth_prob=path)
    net.head = torch.nn.Sequential(torch.nn.Dropout(drop), torch.nn.Linear(768, len(CLASSES)))
    return net


TEACHER = "facebook/vjepa2-vitl-fpc16-256-ssv2"
TRAINED = 8              # dernieres couches entrainees, sur 24 : au-dela, trop long pour une carte gratuite


class Teacher(torch.nn.Module):
    """V-JEPA 2 avec les memes entrees et sorties que notre MViT. config : reseau au hasard, pour les tests."""

    def __init__(self, config=None, trained=TRAINED):
        super().__init__()
        from transformers import VJEPA2Config, VJEPA2ForVideoClassification as V
        if config is None:
            config = VJEPA2Config.from_pretrained(TEACHER)
            config.crop_size = A.SIZE                     # positions relatives : 224 au lieu de 256 sans rien reapprendre
            full, info = V.from_pretrained(TEACHER, config=config, output_loading_info=True)
            assert not info["missing_keys"] and not info.get("mismatched_keys"), info
        else:
            full = V(config)
        enc = full.vjepa2.encoder
        self.embeddings, self.layers, self.norm, self.pooler = enc.embeddings, enc.layer, enc.layernorm, full.pooler
        self.frozen = len(self.layers) - trained
        for m in (self.embeddings, *self.layers[:self.frozen]):
            m.requires_grad_(False)
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(config.hidden_size, len(CLASSES)))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1), persistent=False)

    def forward(self, x):
        x = ((x * STD + MEAN - self.mean) / self.std).transpose(1, 2)
        with torch.no_grad():
            x = self.embeddings(x)
            for m in self.layers[:self.frozen]:
                x = m(x, None)[0]
        for m in self.layers[self.frozen:]:
            x = m(x, None)[0]
        return self.head(self.pooler(self.norm(x)))


def predict(net, root, rows, view, dev, batch, workers):
    net.eval()
    out = []
    dl = torch.utils.data.DataLoader(Clips(root, rows, view), batch, num_workers=workers)
    with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        for x, _ in dl:
            out.append(net(to_net(x, dev)).float().softmax(1).cpu().numpy())
    return np.concatenate(out)


def score(P, rows, say, title):
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    kind = np.array([r["kind"] for r in rows])
    cam, pas = np.isin(kind, ["camera", "passant"]), kind == "passant"
    say(f"\n{title}")
    if (~cam).any():
        for name, k in (("de pres", np.isin(kind, ["pres_val", "pres_reglage"])), ("boire dans une tasse", kind == "tasse_val")):
            if k.any():
                say(f"  {name} : {100 * (P[k].argmax(1) == y[k]).mean():.1f} % justes ({k.sum()} videos)")
        for c in CLASSES:
            k = (kind == "pres_val") & (y == CLASSES.index(c))
            if k.any():
                d = (P[kind == "pres_val"].argmax(1) == CLASSES.index(c)).sum()
                say(f"    {A.NAMES[c]:24s} trouve {100 * (P[k].argmax(1) == y[k]).mean():.0f} % | juste "
                    f"{100 * (P[k].argmax(1) == y[k]).sum() / max(d, 1):.0f} %")
    t, s, l, o = (CLASSES.index(c) for c in ("telephoner", "ecran_telephone", "lire", A.OTHER))
    phone, ph = P[:, t] + P[:, s], cam & np.isin(y, [t, s])
    if not (pas.any() and ph.any()):
        return
    auc = (phone[ph][:, None] > phone[cam & (y == o)][None]).mean()
    for fa in (0.02, 0.05, 0.10):
        a, b = np.quantile(phone[pas], 1 - fa), np.quantile(P[pas, l], 1 - fa)
        say(f"  cameras, {100 * fa:.0f} % de fausses alertes sur les passants : telephone trouve "
            f"{100 * (phone[ph] > a).mean():.0f} % (seuil {a:.2f}), lire {100 * (P[cam & (y == l), l] > b).mean():.0f} % (seuil {b:.2f})")
    say(f"  cameras, telephone contre autre : AUC {auc:.3f} | {ph.sum()} telephone, {(cam & (y == l)).sum()} lire, {pas.sum()} passants")


def decisions(P, seuil):
    """Memes regles que le mode camera de l'application (actions.decide), avec ce seuil pour le telephone."""
    Q, names = A.merge_phone(P, CLASSES)
    top = Q.argmax(1)
    lab = np.array(names)[top]
    return np.where(Q.max(1) >= np.where(lab == A.PHONE, seuil, A.CAMERA_THRESHOLD), lab, A.UNSURE)


def rates(P, rows, seuil):
    """Au seuil donne : telephone et lecture trouves / justes, telephones et alertes annonces a tort."""
    cam = np.array([r["kind"] in ("camera", "passant") for r in rows])
    lab = np.array([A.PHONE if r["label"] in ("telephoner", "ecran_telephone") else r["label"] for r in rows])
    d = decisions(P, seuil)
    mean = lambda x: float(x.mean()) if len(x) else float("nan")
    o = cam & (lab == A.OTHER)
    res = {}
    for c in (A.PHONE, "lire"):
        res[c] = mean(d[cam & (lab == c)] == c), mean(lab[cam & (d == c)] == c)
    return res, mean(d[o] == A.PHONE), mean(~np.isin(d[o], [A.OTHER, A.UNSURE]))


def choose(views, rows, low=0.30):
    """Cadrage et seuil du telephone, sur le reglage seulement : le plus de telephones trouves pour FALSE_ALARMS."""
    near, best = np.array([r["kind"] == "pres_reglage" for r in rows]), None
    if near.any():                       # un cadrage nettement moins bon de pres est ecarte
        y = np.array([CLASSES.index(r["label"]) for r in rows])[near]
        ok = {v: (P[near].argmax(1) == y).mean() for v, P in views.items()}
        views = {v: P for v, P in views.items() if ok[v] >= max(ok.values()) - 0.02}
    for view, P in views.items():
        for t in np.arange(low, 0.96, 0.05).round(2):
            res, fa, _ = rates(P, rows, t)
            if fa <= FALSE_ALARMS and (best is None or res[A.PHONE][0] > best[0]):
                best = res[A.PHONE][0], view, float(t)
    return best[1:] if best else ("haut", 0.95)


def mix(x, y, rng):
    """Melange un lot sur deux avec lui-meme : le modele apprend moins ses exemples par coeur."""
    lam = 1.0 if rng.random() < 0.5 else float(rng.beta(0.3, 0.3))
    idx = torch.randperm(len(y), device=y.device)
    return lam * x + (1 - lam) * x[idx], y[idx], lam


def blend(x, rng):
    """Melange d'images pour l'eleve : le professeur donne son avis sur le melange lui-meme."""
    lam = float(rng.random()) if rng.random() < 0.7 else 1.0
    return lam * x + (1 - lam) * x[torch.randperm(len(x), device=x.device)]


def train(work, out, epochs, batch, per_epoch, hours, lr=1.5e-4, reference=False, keep_every=1,
          close=False, first=None, more=False, teacher=None, tutor=None, start=None):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    workers = min(4, os.cpu_count() or 1) if dev == "cuda" else 0
    rows, root, t0 = json.loads((work / "index.json").read_text()), work / "clips", time.time()
    log = open(out / "resultats.txt", "a")

    def say(*a):
        print(*a, flush=True)
        print(*a, file=log, flush=True)
    tr, val, test = ([r for r in rows if r["part"] == p] for p in ("appr", "reglage", "test"))
    say(f"{len(tr)} extraits d'apprentissage, {len(val)} de reglage, {len(test)} de test (cameras et jours jamais vus)")
    say(collections.Counter((r["kind"], r["label"]) for r in tr))
    if close:
        say("gros plan ; premier modele :", first or "INTROUVABLE")

    net = (teacher or build(0.1, 0.1) if tutor else teacher or build()).to(dev)
    if tutor:
        say("instruit par le professeur ; modele de depart :", start or "MViT d'origine")
        if start:
            z = torch.load(start, map_location="cpu", weights_only=True)
            assert list(z["classes"]) == CLASSES
            net.load_state_dict(z["etat"])
        tutor = tutor.to(dev).eval().requires_grad_(False)
        tpar = torch.nn.DataParallel(tutor) if dev == "cuda" and torch.cuda.device_count() > 1 else tutor
    dest = out / ("professeur.pt" if teacher else "mvit_actions.pt")
    par = torch.nn.DataParallel(net) if dev == "cuda" and torch.cuda.device_count() > 1 else net
    # reference : derniere couche seule, sur les memes extraits (la methode precedente)
    if reference:
        head, net.head = net.head, torch.nn.Identity()
        emb = lambda rs: A.normalize(features(par, root, rs, dev, batch, workers))
        W, b = TA.fit(emb(tr), np.array([CLASSES.index(r["label"]) for r in tr]), len(CLASSES), TC.LAMBDA)
        score(TA.proba(emb(test), W, b), test, say, "REFERENCE, derniere couche seule")
        net.head = head

    # chaque groupe (origine, action) compte autant que la racine de sa taille ; actions a egalite
    grp = collections.Counter((r["kind"], r["label"]) for r in tr)
    tot = collections.Counter()
    for (k, l), n in grp.items():
        tot[l] += n ** 0.5
    w = [1 / (grp[r["kind"], r["label"]] ** 0.5 * tot[r["label"]]) * (3 if r["label"] == A.OTHER else 1) for r in tr]
    slow = [p for n, p in net.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW([dict(params=[p for p in slow if p.ndim > 1], lr=lr / 5, weight_decay=0.05),
                             dict(params=[p for p in slow if p.ndim <= 1], lr=lr / 5, weight_decay=0),
                             dict(params=net.head.parameters(), lr=lr * 3, weight_decay=0.01)])
    steps = epochs * (per_epoch // batch)
    # eleve : duree mal connue, le pas d'apprentissage finit donc toujours bas, meme si le temps manque
    gone = lambda i: max(i / steps, (time.time() - t0) / 3600 / hours if tutor else 0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: float(min((i + 1) / (0.08 * steps + 1),
                                                                0.5 * (1 + np.cos(np.pi * min(gone(i), 1))) + 0.01)))
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    # moyenne glissante des poids : plus stable que les derniers poids
    avg = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(
        min(0.998, 1 - 10 / max(steps, 20))))
    rng = np.random.default_rng(0)
    ck, e0 = out / "reprise.pt", 0
    if ck.exists():
        z = torch.load(ck, map_location=dev)
        net.load_state_dict(z["net"]), opt.load_state_dict(z["opt"]), sched.load_state_dict(z["sched"])
        scaler.load_state_dict(z["scaler"]), avg.load_state_dict(z["avg"])
        e0 = z["epoch"]
        say("reprise au passage", e0 + 1)
    for e in range(e0, epochs):
        par.train()
        sampler = torch.utils.data.WeightedRandomSampler(w, per_epoch, generator=torch.Generator().manual_seed(e))
        dl = torch.utils.data.DataLoader(Clips(root, tr, "+gros_plan" if close else "+varie" if more else None), batch, sampler=sampler, num_workers=workers, drop_last=True)
        tot_l = n = 0
        for x, y in dl:
            opt.zero_grad(set_to_none=True)
            x, y = to_net(x, dev), y.to(dev)
            if tutor:
                x = blend(x, rng)
                with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                    q = tpar(x)
                q = q.float().softmax(1)
            else:
                x, y2, lam = mix(x, y, rng)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                z = par(x)
                loss = torch.nn.functional.kl_div(z.float().log_softmax(1), q, reduction="batchmean") if tutor else sum(a * torch.nn.functional.cross_entropy(z, t, label_smoothing=0.1)
                           for a, t in ((lam, y), (1 - lam, y2)))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt), scaler.update(), sched.step()
            avg.update_parameters(net)
            tot_l, n = tot_l + loss.item(), n + 1
        say(f"passage {e + 1}/{epochs} : perte {tot_l / max(n, 1):.3f}, {(time.time() - t0) / 60:.0f} min")
        if not teacher and ((e + 1) % keep_every == 0 or e + 1 == epochs):      # professeur : 3 Go par point de reprise
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            scaler=scaler.state_dict(), avg=avg.state_dict(), epoch=e + 1), work / "reprise.pt")
            copy(work / "reprise.pt", ck)
        if (time.time() - t0) / 3600 > hours:
            say("temps limite atteint : entrainement ecourte")
            break
    net.load_state_dict(avg.module.state_dict())
    if close:
        measure_close(net, par, root, val, test, first, out, say, dev, batch, workers)
        ck.unlink(missing_ok=True)
        return say("\nfini :", out / "mvit_gros_plan.pt")
    crops = ("corps", "haut", "gros_plan") if more else ("corps", "haut")
    views = {v: predict(par, root, val, v, dev, batch, workers) for v in crops}
    view, seuil = choose(views, val)
    say(f"\nCHOISI SUR LE REGLAGE : cadrage « {view} », seuil du telephone {seuil:.2f}")
    # modele ecrit avant la mesure : une panne pendant le test ne fait rien perdre
    torch.save({"etat": {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()},
                "classes": CLASSES, "cadrage": view, "seuil_telephone": seuil}, dest)
    for v, P in views.items() if more else ():
        score(P, val, say, f"REGLAGE, cadrage {v}")
    final = {v: predict(par, root, test, v, dev, batch, workers) for v in crops}
    for name, P, rs in (("reglage", views[view], val), ("TEST", final[view], test)):
        res, fa, alert = rates(P, rs, seuil)
        say(f"{name} aux seuils choisis : " + ", ".join(f"{A.NAMES[c]} trouve {100 * a:.0f} % / juste {100 * b:.0f} %"
                                                       for c, (a, b) in res.items())
            + f" | fausses alertes {100 * alert:.0f} %, dont telephone {100 * fa:.0f} %")
    for v, P in final.items():
        score(P, test, say, f"TEST, cadrage {v}{' (choisi)' if v == view else ''}")
    np.savez(out / "predictions.npz", rows=json.dumps(test), rows_reglage=json.dumps(val), **final,
             **{f"reglage_{v}": P for v, P in views.items()})
    ck.unlink(missing_ok=True)
    say("\nfini :", dest)


def measure_close(net, par, root, val, test, first, out, say, dev, batch, workers):
    """Deuxieme modele : seuil du telephone choisi sur le reglage, seul et reuni avec le premier, puis test."""
    state = {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}
    keep = {"etat": state, "classes": CLASSES, "cadrage": "gros_plan"}
    torch.save(keep, out / "mvit_gros_plan.pt")          # avant la mesure : une panne ne fait rien perdre
    P = {"gros_plan": {n: predict(par, root, rs, "gros_plan", dev, batch, workers) for n, rs in (("reglage", val), ("test", test))}}
    if first:
        z = torch.load(first, map_location="cpu", weights_only=True)
        assert list(z["classes"]) == CLASSES
        net.load_state_dict(z["etat"])
        P["premier"] = {n: predict(par, root, rs, z["cadrage"], dev, batch, workers)
                        for n, rs in (("reglage", val), ("test", test))}
        P["premier_gros_plan"] = {n: predict(par, root, rs, "gros_plan", dev, batch, workers)
                                  for n, rs in (("reglage", val), ("test", test))}
        P["reunis"] = {n: together(P["premier"][n], P["gros_plan"][n]) for n in ("reglage", "test")}
    else:
        say("premier modele introuvable : le deuxieme est mesure seul")
    np.savez(out / "predictions.npz", rows=json.dumps(test), rows_reglage=json.dumps(val),
             **{f"{m}_{n}": p for m, d in P.items() for n, p in d.items()})
    seuils = {}
    for m, d in P.items():
        seuils[m] = choose({m: d["reglage"]}, val, 0.10)[1]      # deux avis reunis sont plus prudents
        for n, rs in (("reglage", val), ("test", test)):
            res, fa, alert = rates(d[n], rs, seuils[m])
            say(f"{m}, {n}, seuil {seuils[m]:.2f} : " + ", ".join(
                f"{A.NAMES[c]} trouve {100 * a:.0f} % / juste {100 * b:.0f} %" for c, (a, b) in res.items())
                + f" | fausses alertes {100 * alert:.0f} %, dont telephone {100 * fa:.0f} %")
        score(d["test"], test, say, f"TEST, {m}")
    torch.save({**keep, "seuil_telephone": seuils["gros_plan"], "seuil_reunis": seuils.get("reunis")},
               out / "mvit_gros_plan.pt")


def archive(work, out, limit=15e9):
    """Garde les extraits prepares, sauf s'ils depassent la place offerte par Kaggle (20 Go)."""
    size = sum(f.stat().st_size for f in (work / "clips").iterdir())
    print(f"extraits : {size / 1e9:.1f} Go", flush=True)
    if size > limit:
        return print("trop gros : extraits non gardes", flush=True)
    with tarfile.open(out / "extraits.tar", "w") as t:
        t.add(work / "index.json", "index.json")
        t.add(work / "clips", "clips")


def unpack(source, work):
    """Reprend les extraits prepares par le calcul du professeur ; False s'ils n'ont pas ete gardes."""
    tar = next(iter(sorted(source.rglob("extraits.tar"))), None)
    if tar is None:
        return False
    with tarfile.open(tar) as t:
        t.extractall(work, filter="data")
    return True


def prepare_unlabelled(work, scenes, minutes):
    """Passants en plus, des cameras d'apprentissage seulement : le professeur dira ce qu'ils font."""
    t0, rows = time.time(), json.loads((work / "index.json").read_text())
    d = work / "meva/sans_etiquette"
    TC.prepare(d, collections.Counter(), scenes, keep=lambda v: part(v) == "appr", repo=work / "meva/repo", seed=77, times=8)
    S = json.loads((d / "scenes.json").read_text())
    assert all(part(j["video"]) == "appr" for j in S)
    det, n = A.ActionModel(head=None), 0
    with ThreadPoolExecutor(8) as ex:
        for a in range(0, len(S), 16):
            if (time.time() - t0) / 60 > minutes:
                break
            for k, fr in zip(range(a, a + 16), ex.map(TC.frames, S[a:a + 16])):
                bx = [] if fr is None else TC.find_bystanders(fr, S[k]["exclure"], det, np.random.default_rng(k))
                for i, b in enumerate(bx):
                    name = f"u{k:05d}_{i}.npz"
                    store(work / "clips" / name, fr, b, 768)
                    rows.append(dict(f=name, label=A.OTHER, cam=S[k]["cam"], slot=S[k]["video"][:16], start=S[k]["start"],
                                     kind="sans_etiquette", part="appr"))
                    n += 1
    (work / "index.json").write_text(json.dumps(rows))
    print(f"{n} passants en plus, {(time.time() - t0) / 60:.0f} min", flush=True)


def features(net, root, rows, dev, batch, workers):
    net.eval()
    out = []
    dl = torch.utils.data.DataLoader(Clips(root, rows, "corps"), batch, num_workers=workers)
    with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        for x, _ in dl:
            out.append(net(to_net(x, dev)).float().cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--travail", type=pathlib.Path, default=ROOT / "data/gpu")
    ap.add_argument("--sortie", type=pathlib.Path, default=ROOT / "models")
    ap.add_argument("--passages", type=int, default=16)
    ap.add_argument("--lot", type=int, default=16)
    ap.add_argument("--par-passage", type=int, default=6000)
    ap.add_argument("--heures", type=float, default=7.5, help="arrete l'entrainement proprement apres ce temps")
    ap.add_argument("--exiger-gpu", action="store_true")
    ap.add_argument("--sauvegarde", type=pathlib.Path, help="dossier durable (Google Drive) pour reprendre apres une coupure")
    ap.add_argument("--allege", action="store_true", help="moins d'extraits d'apprentissage, images plus petites")
    ap.add_argument("--preparer", action="store_true", help="prepare les extraits sans entrainer (carte graphique inutile)")
    ap.add_argument("--garder-tous-les", type=int, default=1, help="passages entre deux points de reprise")
    ap.add_argument("--gros-plan", action="store_true", help="deuxieme modele : visage et mains seulement")
    ap.add_argument("--plus", action="store_true", help="bien plus de videos de pres, et trois cadrages")
    ap.add_argument("--premier", type=pathlib.Path, help="dossier ou chercher mvit_actions.pt, le premier modele")
    ap.add_argument("--eleve", type=pathlib.Path, help="dossier du professeur (professeur.pt, extraits.tar) : instruit le petit modele")
    ap.add_argument("--passants", type=int, default=6000, help="avec --eleve : scenes a chercher pour des passants en plus")
    ap.add_argument("--minutes", type=float, default=75, help="avec --eleve : temps maximal pour ces passants")
    ap.add_argument("--professeur", action="store_true", help="avec --plus : gros modele, qui en instruira un petit")
    a = ap.parse_args()
    teacher, tutor, t0 = Teacher() if a.professeur else None, None, time.time()          # d'abord : s'il ne se telecharge pas, autant le savoir tout de suite
    if a.exiger_gpu:
        try:
            torch.ones(8, device="cuda").sum().item()
        except Exception as e:
            sys.exit(f"ARRET : carte graphique absente ou incompatible ({e}). Choisissez GPU T4 x2.")
        print("carte graphique :", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
    a.travail.mkdir(parents=True, exist_ok=True), a.sortie.mkdir(parents=True, exist_ok=True)
    if a.eleve:
        z = torch.load(next(iter(sorted(a.eleve.rglob("professeur.pt")))), map_location="cpu", weights_only=True)
        assert list(z["classes"]) == CLASSES
        tutor = Teacher()
        tutor.load_state_dict(z["etat"])
        if not (a.travail / "index.json").exists() and unpack(a.eleve, a.travail):
            print(f"extraits repris, {(time.time() - t0) / 60:.0f} min", flush=True)
    more = a.plus or bool(a.eleve)
    if not (a.travail / "index.json").exists():
        prepare(a.travail, LIGHT if a.allege else PLAN, a.sauvegarde, 384 if a.allege else 768 if a.gros_plan or more else 2 * SIDE, more)
    if a.eleve and a.passants:
        try:
            prepare_unlabelled(a.travail, a.passants, a.minutes)
        except Exception as e:                             # utile, mais pas indispensable
            print("passants en plus abandonnes :", repr(e), flush=True)
    start = next((f for f in sorted(a.premier.rglob("mvit_actions.pt")) if "actions-3" in str(f)), None) if a.eleve and a.premier else None
    if a.preparer:
        sys.exit(print("Extraits prets : il reste l'entrainement, avec une carte graphique."))
    train(a.travail, a.sortie, a.passages, a.lot, a.par_passage, a.heures, keep_every=a.garder_tous_les,
          close=a.gros_plan, first=next(iter(sorted(a.premier.rglob("mvit_actions.pt"))), None) if a.premier else None, more=more, teacher=teacher,
          tutor=tutor, start=start, **(dict(lr=3e-4) if tutor else {}))
    if a.professeur:
        archive(a.travail, a.sortie)

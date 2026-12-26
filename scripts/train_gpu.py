"""Reentraine MViT v2 en entier (carte graphique) : actions de pres et par cameras fixes.

    python scripts/train_gpu.py --travail /tmp/gpu --sortie /kaggle/working

Prevu pour Kaggle (voir scripts/kaggle_gpu.py). Etapes : preparer les extraits, entrainer, mesurer sur des cameras
et des videos jamais vues. Le nombre de passages est fixe d'avance : le test ne sert a aucun choix.
Ecrit mvit_actions.pt (~70 Mo) et resultats.txt.
"""
import argparse, collections, json, pathlib, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import torch
from src import actions as A
from scripts import train_actions as TA, train_camera as TC

WANT = {"telephoner": 660, "ecran_telephone": 1600, "lire": 600, "autre": 1300}
REPEAT = {"lire": 4}
SCENES = 2200
SIDE = 288               # cote des extraits gardes : plus que 224, pour zoomer sur le haut du corps
MARGIN = 1.35            # marge gardee autour de la personne, pour decaler le cadre au hasard
# Test : cameras ET jours jamais vus. Un meme moment est filme par plusieurs cameras, donc separer
# seulement les cameras laisserait les memes scenes des deux cotes.
TEST_CAMS = {"G421", "G419", "G505", "G329", "G341", "G506", "G423", "G509", "G328"}
TEST_DAYS = {"2018-03-05", "2018-03-07"}
CLASSES = list(A.ACTIONS)
MEAN, STD = 0.45, 0.225


# ---------------- extraits sur disque ----------------
def store(path, fr, box):
    """16 images JPEG autour de la personne, et sa boite dans ces images."""
    x1, y1, x2, y2 = A.square(box, fr[0].shape, MARGIN)
    s = min(1.0, 2 * SIDE / max(x2 - x1, y2 - y1))         # au plus 576 pixels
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


def prepare(work):
    """Remplit work/clips et work/index.json. Reprend la ou il s'etait arrete."""
    clips, meva, close = work / "clips", work / "meva", work / "pres"
    clips.mkdir(parents=True, exist_ok=True)
    if not (meva / "scenes.json").exists():
        TC.prepare(meva, WANT, SCENES, REPEAT)
    TA.download(close)
    det = A.ActionModel(head=None)
    J, S = (json.loads((meva / f).read_text()) for f in ("extraits.json", "scenes.json"))
    index, t0 = [], time.time()

    def positive(k):
        p = clips / f"m{k:05d}.npz"
        if not p.exists():
            fr = TC.frames(J[k])
            if fr is None:
                return []
            b = np.array([x for x in J[k]["boxes"] if x], float)
            store(p, fr, np.r_[b[:, :2].min(0), b[:, 2:].max(0)])
        return [dict(f=p.name, label=J[k]["label"], cam=J[k]["cam"], slot=J[k]["video"][:16], kind="camera")]

    with ThreadPoolExecutor(8) as ex:
        for i, r in enumerate(ex.map(positive, range(len(J)))):
            index += r
            if i % 200 == 0:
                print(f"cameras {i}/{len(J)} ({time.time() - t0:.0f} s)", flush=True)
        for a in range(0, len(S), 16):
            for k, fr in zip(range(a, a + 16), ex.map(TC.frames, S[a:a + 16])):
                bx = [] if fr is None else TC.find_bystanders(fr, S[k]["exclure"], det, np.random.default_rng(k))
                for i, b in enumerate(bx):
                    p = clips / f"p{k:05d}_{i}.npz"
                    store(p, fr, b)
                    index.append(dict(f=p.name, label=A.OTHER, cam=S[k]["cam"], slot=S[k]["video"][:16], kind="passant"))
            if a % 160 == 0:
                print(f"passants {a}/{len(S)} ({time.time() - t0:.0f} s)", flush=True)
    val = {q.stem.split("__", 1)[1][:11] for q in (close / "val").glob("*/*.mp4")}
    for i, q in enumerate(sorted(close.glob("*/*/*.mp4"))):
        split, label, vid = q.parts[-3], q.parts[-2], q.stem.split("__", 1)[1][:11]
        if split == "train" and vid in val:
            continue
        r = TA.middle_clip(q, det)
        if r is not None:
            p = clips / f"k{i:05d}.npz"
            store(p, r[0], r[1])
            index.append(dict(f=p.name, label=label, cam="-", slot="-", kind="pres_" + split))
        if i % 200 == 0:
            print(f"pres {i} ({time.time() - t0:.0f} s)", flush=True)
    (work / "index.json").write_text(json.dumps(index))
    print(collections.Counter((r["kind"], r["label"]) for r in index), flush=True)


# ---------------- donnees ----------------
def upper(box):
    """Haut du corps d'une personne debout ; boite inchangee sinon."""
    b = np.array(box, float)
    if b[3] - b[1] >= 1.5 * (b[2] - b[0]):
        b[3] = b[1] + (b[3] - b[1]) * 0.55
    return b


class Clips(torch.utils.data.Dataset):
    def __init__(self, root, rows, view=None):
        self.root, self.rows, self.view = root, rows, view      # view None : augmentation

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        fr, box = load(self.root / r["f"])
        if self.view is None:
            g = np.random.default_rng(torch.randint(2 ** 31, (1,)).item())
            if g.random() < 0.5:
                box = upper(box)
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
            x = A.crop_clip(fr, upper(box) if self.view == "haut" else box)
        return torch.from_numpy(np.ascontiguousarray(x)), CLASSES.index(r["label"])


def to_net(x, dev):
    return (x.to(dev, non_blocking=True).permute(0, 4, 1, 2, 3).float() / 255 - MEAN) / STD


# ---------------- entrainement ----------------
def build():
    from torchvision.models.video import MViT_V2_S_Weights as W, mvit_v2_s
    net = mvit_v2_s(weights=W.DEFAULT, progress=False)
    net.head = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(768, len(CLASSES)))
    return net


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
        say(f"  de pres : {100 * (P[~cam].argmax(1) == y[~cam]).mean():.1f} % justes ({(~cam).sum()} videos)")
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


def train(work, out, epochs, batch, per_epoch, hours, lr=1.5e-4, reference=True):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    workers = 4 if dev == "cuda" else 0
    rows, root, t0 = json.loads((work / "index.json").read_text()), work / "clips", time.time()
    log = open(out / "resultats.txt", "a")

    def say(*a):
        print(*a, flush=True)
        print(*a, file=log, flush=True)
    c = [r["cam"] in TEST_CAMS for r in rows]
    d = [r["slot"][:10] in TEST_DAYS for r in rows]
    test = [r for r, i, j in zip(rows, c, d) if (i and j) or r["kind"] == "pres_val"]
    tr = [r for r, i, j in zip(rows, c, d) if not i and not j and r["kind"] != "pres_val"]
    say(f"{len(tr)} extraits d'apprentissage, {len(test)} de test (cameras et jours jamais vus)")
    say(collections.Counter((r["kind"], r["label"]) for r in tr))

    net = build().to(dev)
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
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / (0.08 * steps + 1),
                                                                0.5 * (1 + np.cos(np.pi * min(i / steps, 1))) + 0.01))
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    ck, e0 = out / "reprise.pt", 0
    if ck.exists():
        z = torch.load(ck, map_location=dev)
        net.load_state_dict(z["net"]), opt.load_state_dict(z["opt"]), sched.load_state_dict(z["sched"])
        scaler.load_state_dict(z["scaler"])
        e0 = z["epoch"]
        say("reprise au passage", e0 + 1)
    for e in range(e0, epochs):
        par.train()
        sampler = torch.utils.data.WeightedRandomSampler(w, per_epoch, generator=torch.Generator().manual_seed(e))
        dl = torch.utils.data.DataLoader(Clips(root, tr), batch, sampler=sampler, num_workers=workers, drop_last=True)
        tot_l = n = 0
        for x, y in dl:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                loss = torch.nn.functional.cross_entropy(par(to_net(x, dev)), y.to(dev), label_smoothing=0.1)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt), scaler.update(), sched.step()
            tot_l, n = tot_l + loss.item(), n + 1
        say(f"passage {e + 1}/{epochs} : perte {tot_l / max(n, 1):.3f}, {(time.time() - t0) / 60:.0f} min")
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=e + 1), ck)
        if (time.time() - t0) / 3600 > hours:
            say("temps limite atteint : entrainement ecourte")
            break
    a, b = (predict(par, root, test, v, dev, batch, workers) for v in ("corps", "haut"))
    for P, name in ((a, "corps entier"), (b, "haut du corps"), ((a + b) / 2, "les deux")):
        score(P, test, say, f"REENTRAINE EN ENTIER, {name}")
    np.savez(out / "predictions.npz", corps=a, haut=b, rows=json.dumps(test))
    torch.save({"etat": {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()},
                "classes": CLASSES}, out / "mvit_actions.pt")
    ck.unlink(missing_ok=True)
    say("\nfini :", out / "mvit_actions.pt")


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
    ap.add_argument("--passages", type=int, default=12)
    ap.add_argument("--lot", type=int, default=16)
    ap.add_argument("--par-passage", type=int, default=6000)
    ap.add_argument("--heures", type=float, default=7.5, help="arrete l'entrainement proprement apres ce temps")
    ap.add_argument("--exiger-gpu", action="store_true")
    a = ap.parse_args()
    if a.exiger_gpu:
        try:
            torch.ones(8, device="cuda").sum().item()
        except Exception as e:
            sys.exit(f"ARRET : carte graphique absente ou incompatible ({e}). Choisissez GPU T4 x2.")
        print("carte graphique :", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
    a.travail.mkdir(parents=True, exist_ok=True), a.sortie.mkdir(parents=True, exist_ok=True)
    if not (a.travail / "index.json").exists():
        prepare(a.travail)
    train(a.travail, a.sortie, a.passages, a.lot, a.par_passage, a.heures)

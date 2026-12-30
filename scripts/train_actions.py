"""Apprend les actions du quotidien (manger, boire, telephoner...) et les mesure.

    python scripts/train_actions.py --telecharger   # ~1,4 Go de vraies videos (Kinetics-600)
    python scripts/train_actions.py --extraire      # ~1 h sur 4 coeurs, reprend ou il s'est arrete
    python scripts/train_actions.py --apprendre     # quelques secondes, ecrit assets/actions_head.npz

MViT v2 (deja entraine sur Kinetics-400) n'est pas modifie : on apprend une seule couche lineaire.
Les videos que MViT a vues pendant son propre entrainement sont exclues, en apprentissage comme en test.
Reglages (regularisation, seuil d'incertitude) choisis par validation croisee sur l'apprentissage seul.
"""
import argparse, csv, http.client, io, os, pathlib, sys, tarfile, urllib.parse, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src import actions as A

BASE = "https://s3.amazonaws.com/kinetics/"
# action -> (classes Kinetics-600, videos d'apprentissage par classe, videos de test par classe)
SOURCES = {
    "manger": (["eating burger", "eating cake", "eating chips", "eating spaghetti", "eating hotdog",
                "eating doughnuts", "eating ice cream", "eating watermelon", "eating carrots"], 14, 6),
    "boire": (["drinking shots", "tasting beer", "tasting wine"], 40, 14),
    "telephoner": (["talking on cell phone"], 110, 45),
    "ecran_telephone": (["texting", "looking at phone"], 55, 22),
    "fumer": (["smoking"], 110, 45),
    "lire": (["reading book", "reading newspaper"], 55, 22),
    "brosser_dents": (["brushing teeth"], 90, 40),
    "autre": (["answering questions", "laughing", "staring", "yawning", "clapping", "shaking hands",
               "waving hand", "folding clothes", "mopping floor", "washing dishes", "writing", "knitting",
               "jaywalking", "adjusting glasses", "blowing nose", "combing hair", "sneezing", "cooking egg",
               "arguing", "sleeping", "hugging (not baby)", "pushing cart", "playing saxophone",
               "tasting food"], 9, 4),
}
# Entrainement complet (train_gpu.py --plus) : bien plus d'exemples, y compris des videos que MViT a deja vues, ce qui est
# sans danger en apprentissage. « autre » : surtout des gestes qui ressemblent (main au visage, petit objet en main).
MORE = {
    "manger": (["eating burger", "eating cake", "eating chips", "eating spaghetti", "eating hotdog", "eating doughnuts",
                "eating ice cream", "eating watermelon", "eating carrots"], 110),
    "boire": (["sipping cup", "drinking shots", "tasting beer", "tasting wine"], 300),
    "telephoner": (["talking on cell phone"], 900),
    "ecran_telephone": (["texting", "looking at phone"], 600),
    "fumer": (["smoking", "smoking pipe"], 450),
    "lire": (["reading book", "reading newspaper"], 600),
    "brosser_dents": (["brushing teeth"], 600),
    "autre": (["whistling", "playing harmonica", "playing flute", "chewing gum", "putting on lipstick", "blowing nose",
               "adjusting glasses", "trimming or shaving beard", "scrubbing face", "brushing hair", "combing hair",
               "fixing hair", "using remote controller (not gaming)", "shuffling cards", "writing", "drawing",
               "counting money", "opening bottle (not wine)", "making tea", "yawning", "laughing", "sneezing",
               "answering questions", "staring", "arguing", "waving hand", "clapping", "shaking hands", "sleeping",
               "knitting", "folding clothes", "washing dishes", "mopping floor", "jaywalking", "pushing cart",
               "pushing wheelchair", "threading needle", "beatboxing", "crying", "hugging (not baby)"], 45),
}
LOW_TEST = 60          # hauteur (pixels) d'une personne « vue de loin » au test
LOW_TRAIN = (45, 130)  # a l'apprentissage, hauteur tiree au hasard


def fetch(action, name, split, n, seen, out):
    """Lit l'archive en flux et s'arrete des qu'on a n videos (evite de tout telecharger)."""
    d = out / split / action
    d.mkdir(parents=True, exist_ok=True)
    prefix = name.replace(" ", "_") + "__"
    have = len(list(d.glob(prefix + "*.mp4")))
    if have >= n:
        return f"{split} {name} : deja la"
    k, url = 0, f"{BASE}600/{split}/{urllib.parse.quote(name)}.tar.gz"
    try:
        with urllib.request.urlopen(url, timeout=60) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
            for m in t:
                b = os.path.basename(m.name)
                if not (m.isfile() and b.endswith(".mp4")) or b[:11] in seen or m.size > 8e6:
                    continue
                (d / (prefix + b)).write_bytes(t.extractfile(m).read())
                k += 1
                if k >= n:
                    break
    except (OSError, tarfile.TarError, EOFError, zlib.error, http.client.HTTPException) as e:
        return f"{split} {name} : {k} videos, interrompu ({e})"
    return f"{split} {name} : {k} videos"


def seen_by_mvit():
    """Videos de l'entrainement d'origine de MViT (Kinetics-400)."""
    raw = urllib.request.urlopen(BASE + "400/annotations/train.csv", timeout=120).read().decode()
    return {r["youtube_id"] for r in csv.DictReader(io.StringIO(raw))}


def download(out):
    seen = seen_by_mvit()
    jobs = [(a, c, s, n, seen, out) for a, (cs, nt, nv) in SOURCES.items() for c in cs
            for s, n in (("train", nt), ("val", nv))]
    with ThreadPoolExecutor(12) as ex:
        for line in ex.map(lambda j: fetch(*j), jobs):
            print(line, flush=True)


def download_more(out):
    """Videos de MORE, dans out/train, et des tasses jamais vues (« sipping cup », validation) dans out/val."""
    jobs = [(a, c, "train", n, set(), out) for a, (cs, n) in MORE.items() for c in cs]
    jobs.append(("boire", "sipping cup", "val", 40, seen_by_mvit(), out))
    with ThreadPoolExecutor(12) as ex:
        for line in ex.map(lambda j: fetch(*j), jobs):
            print(line, flush=True)


def middle_clip(path, model):
    """(images, boite, trouvee) de l'extrait central, sur la plus grande personne (sinon image entiere)."""
    fr = middle_frames(path)
    return largest_person(fr, model) if fr else None


def middle_frames(path):
    fr = [f for _, f in A.iter_frames(path)]
    if not fr:
        return None
    a = max(0, (len(fr) - A.CLIP_LEN) // 2)
    fr = fr[a:a + A.CLIP_LEN]
    return fr + [fr[-1]] * (A.CLIP_LEN - len(fr))


def largest_person(fr, model):
    tr = A.Tracker()
    for k in range(0, A.CLIP_LEN, A.DET_EVERY):
        tr.update(k, model.people(fr[k]))
    if not tr.tracks:
        h, w = fr[0].shape[:2]
        return fr, np.array([0, 0, w, h], float), False
    area = lambda t: sum((b[2] - b[0]) * (b[3] - b[1]) for b in t.boxes.values())
    bs = np.array(list(max(tr.tracks, key=area).boxes.values()))
    return fr, np.r_[bs[:, :2].min(0), bs[:, 2:].max(0)], True


def cache_name(p):
    return f"{p.parts[-3]}__{p.stem}.npz"      # une meme video peut etre dans train et dans val


def extract(data, cache):
    cache.mkdir(parents=True, exist_ok=True)
    model = A.ActionModel(head=None)
    todo = [p for p in sorted(data.glob("*/*/*.mp4")) if not (cache / cache_name(p)).exists()]
    np.random.default_rng(0).shuffle(todo)
    print(len(todo), "videos a traiter", flush=True)
    for i, p in enumerate(todo):
        r = middle_clip(p, model)
        if r is None:
            print("illisible :", p.name, flush=True)
            continue
        fr, box, found = r
        split, action = p.parts[-3], p.parts[-2]
        low = LOW_TEST if split == "val" else int(np.random.default_rng(i).integers(*LOW_TRAIN))
        emb = model.embed([A.crop_clip(fr, box), A.crop_clip(fr, box, low)])
        np.savez(cache / cache_name(p), emb=emb, split=split, action=action, found=found,
                 vid=p.stem.split("__", 1)[1][:11])
        if (i + 1) % 50 == 0:
            print(i + 1, "/", len(todo), flush=True)


def fit(X, y, n, lam, steps=400):
    """Regression logistique multi-classes (classes equilibrees), descente L-BFGS."""
    import torch
    X, y = torch.tensor(X, dtype=torch.float64), torch.tensor(y)
    W = torch.zeros(n, X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(n, dtype=torch.float64, requires_grad=True)
    w = 1 / torch.bincount(y, minlength=n).clamp(min=1).double()
    opt = torch.optim.LBFGS([W, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ W.T + b, y, weight=w) + lam * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


def proba(X, W, b):
    z = X @ W.T + b
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def report(P, y, classes, thr, title):
    pred, sure = P.argmax(1), P.max(1) >= thr
    print(f"\n{title} : {100 * (pred == y).mean():.1f} % justes sur {len(y)} videos | quand le modele est sur "
          f"({100 * sure.mean():.0f} % des videos) : {100 * (pred == y)[sure].mean():.1f} %")
    other = classes.index(A.OTHER)
    m = y == other
    for t in (thr, 0.8, 0.9):
        s = P.max(1) >= t
        print(f"  seuil {t:.2f} : fausses alertes sur {100 * ((pred != other) & s)[m].mean():.1f} % des videos « autre », "
              f"{100 * ((pred == y) & s)[~m].mean():.0f} % des actions annoncees avec le bon nom")
    for c, name in enumerate(classes):
        m = y == c
        if m.any():
            conf = np.bincount(pred[m], minlength=len(classes))
            conf[c] = 0
            worst = f", surtout pris pour {classes[conf.argmax()]} ({conf.max()})" if conf.max() else ""
            alert = (pred == c) & sure
            prec = f"{100 * (y == c)[alert].mean():3.0f} %" if alert.any() else "  -"
            print(f"  {name:16s} reconnu {100 * (pred[m] == c).mean():3.0f} % (n={m.sum()}) | juste quand annonce : {prec}{worst}")


def train(cache, out):
    Z = [np.load(f) for f in sorted(cache.glob("*.npz"))]
    classes = [a for a in A.ACTIONS]
    split = np.array([str(z["split"]) for z in Z])
    vid = np.array([str(z["vid"]) for z in Z])
    y = np.array([classes.index(str(z["action"])) for z in Z])
    E = np.stack([A.normalize(z["emb"]) for z in Z])          # (videos, 2 vues, 768)
    test = split == "val"
    tr = ~test & ~np.isin(vid, vid[test])
    print(f"{tr.sum()} videos d'apprentissage, {test.sum()} de test ; personne trouvee dans "
          f"{100 * np.mean([bool(z['found']) for z in Z]):.0f} %")
    Xt, yt = E[tr], y[tr]
    _, g = np.unique(vid[tr], return_inverse=True)
    fold = np.random.default_rng(0).permutation(g.max() + 1)[g] % 5
    best = None
    for lam in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3):
        P = np.zeros((len(yt), 2, len(classes)))
        for k in range(5):
            a, v = fold != k, fold == k
            W, b = fit(Xt[a].reshape(-1, 768), np.repeat(yt[a], 2), len(classes), lam)
            P[v] = proba(Xt[v].reshape(-1, 768), W, b).reshape(-1, 2, len(classes))
        nll = -np.log(P[np.arange(len(yt)), :, yt] + 1e-12).mean()
        acc = (P.argmax(2) == yt[:, None]).mean()
        print(f"  lambda {lam:g} : validation croisee {100 * acc:.1f} %, perte {nll:.3f}")
        if best is None or nll < best[0]:
            best = (nll, lam, P)
    _, lam, P = best
    # seuil : le plus petit qui donne 90 % de reponses justes quand le modele se dit sur
    p, ok = P.max(2).ravel(), (P.argmax(2) == yt[:, None]).ravel()
    thr = next((t for t in np.arange(0.2, 0.95, 0.01) if (p >= t).any() and ok[p >= t].mean() >= 0.90), 0.95)
    W, b = fit(Xt.reshape(-1, 768), np.repeat(yt, 2), len(classes), lam)
    print(f"lambda {lam:g}, seuil {thr:.2f}")
    report(proba(E[test][:, 0], W, b), y[test], classes, thr, "De pres")
    report(proba(E[test][:, 1], W, b), y[test], classes, thr, f"De loin (personne haute de {LOW_TEST} pixels)")
    out.parent.mkdir(exist_ok=True)
    np.savez(out, W=W.astype(np.float32), b=b.astype(np.float32), classes=np.array(classes), seuil=thr)
    print("\necrit :", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for o in ("telecharger", "extraire", "apprendre"):
        ap.add_argument("--" + o, action="store_true")
    ap.add_argument("--data", type=pathlib.Path, default=ROOT / "data/actions/videos")
    ap.add_argument("--cache", type=pathlib.Path, default=ROOT / "data/actions/descriptions")
    ap.add_argument("--sortie", type=pathlib.Path, default=A.HEAD_FILE)
    a = ap.parse_args()
    if a.telecharger:
        download(a.data)
    if a.extraire:
        extract(a.data, a.cache)
    if a.apprendre:
        train(a.cache, a.sortie)
    if not (a.telecharger or a.extraire or a.apprendre):
        ap.print_help()

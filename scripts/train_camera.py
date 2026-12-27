"""Apprend les actions vues par des cameras fixes (telephone, lecture) et les mesure sur des cameras jamais vues.

    python scripts/train_camera.py --preparer     # annotations MEVA (~4 Go), choisit 1200 extraits
    python scripts/train_camera.py --extraire     # ~20 a 40 min, lit les videos par morceaux (reprend si interrompu)
    python scripts/train_camera.py --apprendre    # quelques secondes, ecrit assets/actions_head_camera.npz

Donnees : MEVA (Kitware / IARPA, https://mevadata.org), licence CC BY 4.0, acteurs consentants.
Demande git et ffmpeg, et les descriptions produites par train_actions.py --extraire (videos de pres).
"""
import argparse, collections, functools, glob, json, os, pathlib, re, subprocess, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src import actions as A
from scripts.train_actions import fit, proba

BUCKET = "https://mevadata-public-01.s3.amazonaws.com/"
REPO = "https://gitlab.kitware.com/meva/meva-data-repo.git"
SUB = "annotation/DIVA-phase-2/MEVA/"
LABELS = {"person_talks_on_phone": "telephoner", "person_texts_on_phone": "ecran_telephone",
          "person_reads_document": "lire"}
WANT = {"telephoner": 350, "ecran_telephone": 300, "lire": 200, "autre": 350}
SPAN = 4 * A.CLIP_LEN     # images a 30 i/s couvertes par un extrait
LAMBDA = 1e-4             # comme train_actions.py
FOLDS = 6
SCENES = 600              # moments ou il se passe quelque chose, d'ou l'on prend 3 passants au plus


def list_videos():
    out, tok = {}, None
    while True:
        u = BUCKET + "?list-type=2&prefix=drops-123-r13/" + (
            "&continuation-token=" + urllib.parse.quote(tok, safe="") if tok else "")
        t = urllib.request.urlopen(u, timeout=60).read().decode()
        for k in re.findall(r"<Key>([^<]*\.r13\.avi)</Key>", t):
            out[os.path.basename(k)[:-len(".r13.avi")]] = k
        m = re.search("<NextContinuationToken>([^<]*)", t)
        if not m:
            return out
        tok = m[1]


def candidates(repo, vids, rng):
    """{action: [(fichier, video, personne, debut, fin)]} ; ecarte les personnes qui font deux de ces actions a la fois."""
    out = collections.defaultdict(list)
    for f in sorted(glob.glob(str(repo / SUB / "kitware*/**/*.activities.yml"), recursive=True)):
        n = os.path.basename(f)[:-len(".activities.yml")]
        if n not in vids:
            continue
        spans = collections.defaultdict(list)
        for line in open(f):
            m = re.search(r"'act2': \{'(\w+)'", line)
            if m and not m[1].startswith("empty"):
                for i, s, e in re.findall(r"'id1': (\d+), 'timespan': \[\{'tsr0': \[(\d+), (\d+)\]", line):
                    spans[int(i)].append((m[1], int(s), int(e)))
        for i, sp in spans.items():
            pos = [x for x in sp if x[0] in LABELS]
            for a, s, e in pos:
                if e - s >= SPAN and not any(b != a and s < e2 and s2 < e for b, s2, e2 in pos):
                    out[LABELS[a]].append((f, n, i, s, e))
            if not pos:
                a, s, e = sp[rng.integers(len(sp))]
                if a.startswith(("person", "hand")):
                    out["autre"].append((f, n, i, s, e))
    return out


def scenes(repo, vids, rng, total=SCENES, keep=None, times=1):
    """Moments ou il y a de l'activite, avec les boites des personnes au telephone ou en train de lire (a exclure).

    Sans ces passants, les seuls « autre » appris sont des gens qui bougent (porte, voiture...), et toute
    personne debout, immobile et lointaine est prise pour quelqu'un au telephone.
    times : instants tires dans une meme sequence."""
    by, out = collections.defaultdict(list), []
    fs = sorted(glob.glob(str(repo / SUB / "kitware*/**/*.activities.yml"), recursive=True)) * times
    for x in rng.permutation(len(fs)):
        n = os.path.basename(fs[x])[:-len(".activities.yml")]
        if n in vids and (keep is None or keep(n)):
            by[n.split(".")[-1]].append((fs[x], n))
    while len(out) < total and any(by.values()):
        for c in sorted(by):
            if not by[c] or len(out) >= total:
                continue
            f, n = by[c].pop()
            txt = open(f).read()
            times = [int(t) for t in re.findall(r"'tsr0': \[(\d+),", txt)]
            if not times:                      # sequence sans personne
                continue
            st, ids = int(np.clip(times[rng.integers(len(times))] - 30, 0, 8900)), set()
            for line in txt.splitlines():
                if any(a in line for a in LABELS):
                    ids |= {int(i) for i in re.findall(r"'id1': (\d+)", line)}
            ban = []
            for line in open(f.replace("activities", "geom")) if ids else ():
                m = re.search(r"'g0': '(-?\d+) (-?\d+) (-?\d+) (-?\d+)'.*'id1': (\d+),.*'ts0': (\d+)", line)
                if m and int(m[5]) in ids and st <= int(m[6]) < st + SPAN and (int(m[6]) - st) % 15 == 0:
                    ban.append([int(m[q]) for q in (1, 2, 3, 4)])
            out.append(dict(video=n, key=vids[n], cam=c, start=st, exclure=ban))
    return out


def spread(rows, n):
    """Coupe chaque action en n moments au plus, separes, d'au moins 4 s : (fichier, video, personne, debut, fin)."""
    out = []
    for f, v, i, s, e in rows:
        k = int(np.clip((e - s) // (2 * SPAN), 1, n))
        cut = np.linspace(s, e, k + 1).astype(int)
        out += [(f, v, i, int(a), int(b)) for a, b in zip(cut[:-1], cut[1:])]
    return out


def prepare(data, want=WANT, total=SCENES, repeat=None, moments=None, keep=None, repo=None, seed=0,
            times=1):
    """repeat : {action: n}, tire jusqu'a n moments au hasard dans une meme action (toutes rares dans MEVA).
    moments : {action: n}, pareil mais avec des moments separes. keep(video) : ne garde que ces videos."""
    repo = repo or data / "repo"
    data.mkdir(parents=True, exist_ok=True)
    if not repo.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", REPO, str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "sparse-checkout", "set", "--no-cone", "/LICENSE",
                        f"/{SUB}kitware/", f"/{SUB}kitware-meva-training/"], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout"], check=True)
    rng, vids = np.random.default_rng(seed), list_videos()
    pick = []
    for lab, rows in candidates(repo, vids, rng).items():
        if keep is not None:
            rows = [r for r in rows if keep(r[1])]
        rows = rows * (repeat or {}).get(lab, 1)
        if moments:
            rows = spread(rows, moments.get(lab, 1))
        by, got = collections.defaultdict(list), []
        for x in rng.permutation(len(rows)):
            by[rows[x][1].split(".")[-1]].append(rows[x])
        n = want[lab] * (3 if lab == "autre" else 1.25)       # marge : certains extraits seront ecartes
        while len(got) < n and any(by.values()):               # tour de role entre cameras
            got += [by[c].pop() for c in sorted(by) if by[c]]
        pick += [(lab,) + g for g in got]
    byf = collections.defaultdict(list)
    for p in pick:
        byf[p[1]].append(p)
    out, count = [], collections.Counter()
    for f, ps in byf.items():
        ids, geo = {p[3] for p in ps}, collections.defaultdict(dict)
        people = {int(x) for x in re.findall(r"'person': 1.0\}, 'id1': (\d+)", open(f.replace("activities", "types")).read())}
        for line in open(f.replace("activities", "geom")):
            m = re.search(r"'g0': '(-?\d+) (-?\d+) (-?\d+) (-?\d+)'.*'id1': (\d+),.*'ts0': (\d+)", line)
            if m and int(m[5]) in ids:
                geo[int(m[5])][int(m[6])] = [int(m[q]) for q in (1, 2, 3, 4)]
        for lab, _, n, i, s, e in ps:
            g = geo[i]
            if i not in people or not g:
                continue
            if lab == "autre" and e - s < SPAN:
                s, e = (s + e) // 2 - 40, (s + e) // 2 + 40
            s, e = max(s, min(g)), min(e, max(g))
            if e - s < SPAN:
                continue
            st = int(rng.integers(s, e - SPAN + 1))
            boxes = [g.get(st + 4 * j) for j in range(A.CLIP_LEN)]
            ok = [b for b in boxes if b]
            if len(ok) >= 12 and np.median([b[3] - b[1] for b in ok]) >= 60:
                out.append(dict(video=n, key=vids[n], cam=n.split(".")[-1], label=lab, start=st, boxes=boxes))
    fin = []
    for o in out:
        if count[o["label"]] < want[o["label"]]:
            count[o["label"]] += 1
            fin.append(o)
    rng.shuffle(fin)
    (data / "extraits.json").write_text(json.dumps(fin))
    sc = scenes(repo, vids, np.random.default_rng(seed + 1), total, keep, times)
    (data / "scenes.json").write_text(json.dumps(sc))
    print(len(fin), "extraits :", dict(count), "|", len(sc), "scenes de passants")


@functools.lru_cache(None)
def size(cam, key):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                        BUCKET + key], capture_output=True, text=True, check=True).stdout
    return tuple(map(int, r.strip().split(",")[:2]))


SIZES = {}


def frames(j):
    """Les CLIP_LEN images d'un extrait, lues par requetes partielles ; None apres trois echecs."""
    if j["cam"] not in SIZES:
        SIZES[j["cam"]] = size(j["cam"], j["key"])
    w, h = SIZES[j["cam"]]
    for _ in range(3):
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-ss", f"{j['start'] / 30:.3f}", "-i",
                                BUCKET + j["key"], "-vf", "select='not(mod(n,4))'", "-vsync", "0", "-frames:v",
                                str(A.CLIP_LEN), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                               capture_output=True, timeout=120).stdout
        except subprocess.TimeoutExpired:
            continue
        if len(r) == A.CLIP_LEN * w * h * 3:
            return list(np.frombuffer(r, np.uint8).reshape(A.CLIP_LEN, h, w, 3))
    return None


def find_bystanders(fr, ban, model, rng, n=3):
    """Boites de n personnes au plus, trouvees par le detecteur, hors de celles a exclure."""
    tr = A.Tracker(every=A.CLIP_LEN - 1)
    for f in (0, A.CLIP_LEN - 1):
        tr.update(f, model.people(fr[f], camera=True))
    boxes = []
    for t in tr.tracks:
        b = np.array(list(t.boxes.values()))
        b = np.r_[b[:, :2].min(0), b[:, 2:].max(0)]
        if len(t.boxes) == 2 and b[3] - b[1] >= 60 and all(A.iou(b, x) < 0.05 for x in ban):
            boxes.append(b)
    return [boxes[i] for i in rng.permutation(len(boxes))[:n]]


def bystanders(fr, ban, model, rng, n=3):
    return [A.crop_clip(fr, b) for b in find_bystanders(fr, ban, model, rng, n)]


def extract(data):
    J, d = json.loads((data / "extraits.json").read_text()), data / "descriptions"
    S, ds = json.loads((data / "scenes.json").read_text()), data / "passants"
    d.mkdir(exist_ok=True), ds.mkdir(exist_ok=True)

    def fetch(k):
        fr = frames(J[k])
        if fr is None:
            return None
        b = np.array([x for x in J[k]["boxes"] if x], float)
        return A.crop_clip(fr, np.r_[b[:, :2].min(0), b[:, 2:].max(0)])

    model = A.ActionModel(head=None)
    todo = [k for k in range(len(J)) if not (d / f"{k:04d}.npy").exists()]
    with ThreadPoolExecutor(4) as ex:
        for a in range(0, len(todo), 16):                      # par paquets : memoire limitee
            for k, clip in zip(todo[a:a + 16], ex.map(fetch, todo[a:a + 16])):
                if clip is None:
                    print("illisible :", J[k]["video"], flush=True)
                else:
                    np.save(d / f"{k:04d}.npy", model.embed([clip])[0])
            print(min(a + 16, len(todo)), "/", len(todo), flush=True)
        todo = [k for k in range(len(S)) if not (ds / f"{k:04d}.npy").exists()]
        for a in range(0, len(todo), 4):
            for k, fr in zip(todo[a:a + 4], ex.map(lambda k: frames(S[k]), todo[a:a + 4])):
                clips = [] if fr is None else bystanders(fr, S[k]["exclure"], model, np.random.default_rng(k))
                np.save(ds / f"{k:04d}.npy", model.embed(clips))
            print("passants :", min(a + 4, len(todo)), "/", len(todo), flush=True)


def report(P, y, classes, title, passant):
    """Chaque groupe de test est juge par une couche qui n'a vu que la moitie des moments : plutot pessimiste."""
    i, o = classes.index("lire"), classes.index(A.OTHER)
    t, s = classes.index("telephoner"), classes.index("ecran_telephone")
    pr, ph = P.argmax(1), np.isin(y, [t, s])
    print(f"\n{title}\n  meilleure reponse : telephoner {100 * (pr == t)[y == t].mean():.0f} %, ecran "
          f"{100 * (pr == s)[y == s].mean():.0f} %, lire {100 * (pr == i)[y == i].mean():.0f} %")
    M, names = A.merge_phone(P, classes)
    phone, read = M[:, names.index(A.PHONE)], M[:, names.index("lire")]
    a, l = np.quantile(phone[passant], 0.95), np.quantile(read[passant], 0.95)
    print(f"  a 5 % de fausses alertes sur les passants : telephone trouve {100 * (phone[ph] > a).mean():.0f} %, "
          f"lire {100 * (read[y == i] > l).mean():.0f} %")
    for thr in (A.CAMERA_THRESHOLD, A.STRICT):
        lab = np.array([A.decide(p, names, thr) for p in M])
        a, l = lab == A.PHONE, lab == "lire"
        print(f"  seuil {thr} : telephone (appel ou ecran) trouve {100 * a[ph].mean():.0f} %, juste {100 * ph[a].mean():.0f} % "
              f"| lire trouve {100 * l[y == i].mean():.0f} %, juste {100 * (y == i)[l].mean():.0f} % | fausses alertes "
              f"{100 * np.mean([x not in (A.OTHER, A.UNSURE) for x in lab[(y == o) & ~passant]]):.0f} % des actifs, "
              f"{100 * np.mean([x not in (A.OTHER, A.UNSURE) for x in lab[passant]]):.0f} % des {passant.sum()} passants")


def make_folds(cam, n=FOLDS):
    """Groupes de cameras, de tailles proches."""
    cam, out = np.asarray(cam), [[] for _ in range(n)]
    for c in sorted(set(cam), key=lambda c: (-(cam == c).sum(), c)):
        min(out, key=lambda f: sum((cam == q).sum() for q in f)).append(c)
    return out


def train(data, cache, out):
    classes = list(A.ACTIONS)
    J = json.loads((data / "extraits.json").read_text())
    ks = [k for k in range(len(J)) if (data / f"descriptions/{k:04d}.npy").exists()]
    X = A.normalize(np.stack([np.load(data / f"descriptions/{k:04d}.npy") for k in ks]))
    y = np.array([classes.index(J[k]["label"]) for k in ks])
    cam = np.array(["gymnase" if J[k]["cam"] in ("G299", "G330") else J[k]["cam"] for k in ks])   # meme salle
    slot = np.array([J[k]["video"][:16] for k in ks])          # jour et heure
    passant = np.zeros(len(y), bool)
    for k, sc in enumerate(json.loads((data / "scenes.json").read_text())):
        f = data / f"passants/{k:04d}.npy"
        e = np.load(f) if f.exists() else np.zeros((0, 768))
        if len(e):
            c = "gymnase" if sc["cam"] in ("G299", "G330") else sc["cam"]
            X, y = np.r_[X, A.normalize(e)], np.r_[y, [classes.index(A.OTHER)] * len(e)]
            cam, slot = np.r_[cam, [c] * len(e)], np.r_[slot, [sc["video"][:16]] * len(e)]
            passant = np.r_[passant, np.ones(len(e), bool)]
    Z = [np.load(f) for f in sorted(cache.glob("*.npz"))]
    split, vid = (np.array([str(z[n]) for z in Z]) for n in ("split", "vid"))
    kx = np.stack([A.normalize(z["emb"]) for z in Z])
    ky = np.array([classes.index(str(z["action"])) for z in Z])
    val = split == "val"
    tr = ~val & ~np.isin(vid, vid[val])
    KX, KY = kx[tr].reshape(-1, 768), np.repeat(ky[tr], 2)
    P = np.zeros((len(y), len(classes)))
    halves = {q: h for q, h in zip(sorted(set(slot)), np.random.default_rng(0).integers(2, size=len(set(slot))))}
    half = np.array([halves[q] for q in slot])
    for f in make_folds(cam):                    # jamais la meme camera, ni le meme moment (filme par plusieurs)
        for h in (0, 1):
            te, t = np.isin(cam, f) & (half == h), ~np.isin(cam, f) & (half != h)
            P[te] = proba(X[te], *fit(np.r_[KX, X[t]], np.r_[KY, y[t]], len(classes), LAMBDA))
    old = np.load(A.HEAD_FILE)
    report(proba(X, old["W"], old["b"]), y, classes, f"Couche du mode normal, {len(y)} extraits de cameras fixes", passant)
    report(P, y, classes, "Couche camera, cameras jamais vues a l'apprentissage", passant)
    W, b = fit(np.r_[KX, X], np.r_[KY, y], len(classes), LAMBDA)
    print(f"\nVideos de pres (Kinetics, test) : {100 * (proba(kx[val][:, 0], W, b).argmax(1) == ky[val]).mean():.1f} % justes")
    np.savez(out, W=W.astype(np.float32), b=b.astype(np.float32), classes=np.array(classes), seuil=A.CAMERA_THRESHOLD)
    print("ecrit :", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for o in ("preparer", "extraire", "apprendre"):
        ap.add_argument("--" + o, action="store_true")
    ap.add_argument("--data", type=pathlib.Path, default=ROOT / "data/meva")
    ap.add_argument("--cache", type=pathlib.Path, default=ROOT / "data/actions/descriptions")
    ap.add_argument("--sortie", type=pathlib.Path, default=A.CAMERA_HEAD_FILE)
    a = ap.parse_args()
    if a.preparer:
        prepare(a.data)
    if a.extraire:
        extract(a.data)
    if a.apprendre:
        train(a.data, a.cache, a.sortie)
    if not (a.preparer or a.extraire or a.apprendre):
        ap.print_help()

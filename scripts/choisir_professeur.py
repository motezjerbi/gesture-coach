"""Petit et gros modele ensemble : le petit regarde tout le monde, le gros (professeur) n'est appele que dans le doute.

    python scripts/choisir_professeur.py --entree /kaggle/input --sortie /kaggle/working

Prevu pour Kaggle (python scripts/kaggle_gpu.py envoyer duo). Tous les avis sont calcules une fois sur les 71 videos
entieres ; toutes les facons de les reunir s'en deduisent. Regles fixees avant la mesure, sur le REGLAGE seulement :
1. telephone : note comme dans choisir_recette.py ; a moins de 2 points de la meilleure, on garde la plus rapide ;
2. seuil : le plus bas qui ne donne pas plus de fausses alertes que l'application actuelle ;
3. autres actions : le gros modele aide aussi quand le petit est peu sur de lui, avec le doute le plus etroit a moins d'un
   point de la meilleure part de bonnes reponses sur les videos de pres de reglage.
Le test ne sert qu'a la mesure finale.
"""
import argparse, gzip, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from src import actions as A
from scripts import choisir_recette as R, mesurer_videos as M, train_gpu as G

C = G.CLASSES
VIEWS = {"Nc": ("N", "corps"), "Ng": ("N", "gros_plan"), "G": ("G", "gros_plan"),
         "Tc": ("T", "corps"), "Th": ("T", "haut"), "Tg": ("T", "gros_plan")}
EXPERTS = {"large": ["Tc"], "buste": ["Th"], "gros plan": ["Tg"], "buste et gros plan": ["Th", "Tg"],
           "buste, et petit modele": ["Th", "Nc"]}
GATES = (0.02, 0.05, 0.10, 0.20, 0.30)
DOUBTS = (0, 0.5, 0.6, 0.7, 0.8, 0.9)
SLOW = 3.4               # un avis du gros modele allege (int8) : autant de temps que 3,4 du petit, sur 4 coeurs


def duo(P, experts, gate, doubt=0.0):
    """(probabilites, extraits confies au gros modele). doubt : le gros aide aussi si le petit est moins sur que cela."""
    base = np.asarray(P["Nc"], float)
    Q, _ = A.merge_phone(base, C)
    unsure = Q.max(1) < doubt
    see = (Q[:, -1] >= gate) | unsure
    rest = np.where(unsure[:, None], G.together(base, P[experts[0]]), base)
    return np.where(see[:, None], A.add_phone(rest, [P[e] for e in experts], C), base), see


def recipe(name, gate, doubt=0.0):
    return lambda P: duo(P, EXPERTS[name], gate, doubt)


def load(V, name, gate, doubt=0.0):
    """Temps de calcul par extrait, en avis du petit modele ; et part des extraits confies au gros."""
    see = np.concatenate([duo(R.split(x), EXPERTS[name], gate, doubt)[1] for _, raw in V for x in raw.values()])
    return 1 + SLOW * see.mean() * sum(e[0] == "T" for e in EXPERTS[name]), see.mean()


def app_cost(V):
    return 1 + 2 * np.mean(np.concatenate([A.merge_phone(R.split(x)["Nc"], C)[0][:, -1] >= A.TOGETHER_FROM
                                           for _, raw in V for x in raw.values()]))


class Big:
    """Le professeur, avec les memes appels que notre petit modele."""

    def __init__(self, path, teacher=None, keep=48):
        z = torch.load(path, map_location="cpu", weights_only=True)
        assert list(z["classes"]) == C
        self.net = teacher or G.Teacher()
        self.net.load_state_dict(z["etat"])
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.net.eval().to(self.dev)
        self.seen, self.keep = [], keep

    @torch.inference_mode()
    def run(self, clips, net, dev):
        x = G.to_net(torch.from_numpy(np.stack(clips)), dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            return net(x).float().softmax(1).cpu().numpy()

    def embed(self, clips):
        if len(self.seen) < self.keep:
            self.seen += clips[:1]
        return np.concatenate([self.run(clips[i:i + 8], self.net, self.dev) for i in range(0, len(clips), 8)])

    def classify(self, p, camera=False):
        return p

    def light(self):
        """Version allegee pour un PC (calculs sur 8 bits) : donne-t-elle les memes reponses ?"""
        p = np.concatenate([self.run([c], self.net, self.dev) for c in self.seen])
        small = torch.ao.quantization.quantize_dynamic(self.net.cpu().float(), {torch.nn.Linear}, dtype=torch.qint8)
        q = np.concatenate([self.run([c], small, "cpu") for c in self.seen])
        a, b = (A.merge_phone(x, C)[0] for x in (p, q))
        return len(p), np.abs(a[:, -1] - b[:, -1]), (a.argmax(1) == b.argmax(1)).mean()


def close_clips(entree, part):
    """Videos de pres : (vraie action, {avis})."""
    new, prof = (np.load(next(p for p in sorted(entree.rglob("predictions.npz")) if k in str(p))) for k in ("actions-3", "professeur"))
    kind = "pres_reglage" if part == "reglage" else "pres_val"
    rows = [r for r in json.loads(str(new["rows_reglage" if part == "reglage" else "rows"])) if r["kind"] == kind]
    i, t = R.align(rows, prof, part)
    rows = [rows[k] for k in i]
    _, n = R.align(rows, new, part)
    return np.array([C.index(r["label"]) for r in rows]), {"Nc": n["corps"], "Ng": n["gros_plan"], "Tc": t["corps"], "Th": t["haut"], "Tg": t["gros_plan"]}


def clips_with_teacher(entree):
    T = np.load(next(p for p in sorted(entree.rglob("predictions.npz")) if "professeur" in str(p)))
    out = {}
    for part, (rows, P) in R.load_clips(entree).items():
        i, t = R.align(rows, T, part)
        out[part] = [rows[k] for k in i], {k: v[i] for k, v in P.items()} | {"Tc": t["corps"], "Th": t["haut"], "Tg": t["gros_plan"]}
    return out


def choose(V, clips, near, say):
    """(nom, doute du telephone, doute des autres actions, seuil), sur le reglage seulement."""
    rows, P = clips
    base = "application"
    now = np.mean([R.video_rates(R.video_counts(V, base, [R.NOW])[R.NOW])[0], R.clip_rates(R.mix(P, base), rows, R.NOW)[0]])
    ref = app_cost(V)

    def judge(r):
        vc, Q = R.video_counts(V, r, R.GRID), R.mix(P, r)
        v, c = [R.video_rates(vc[s]) for s in R.GRID], [R.clip_rates(Q, rows, s) for s in R.GRID]
        ok = [i for i in range(len(R.GRID)) if (v[i][0] + c[i][0]) / 2 <= now + 1e-9]
        i = min(ok) if ok else len(R.GRID) - 1
        return (R.curve(v) + R.curve(c)) / 2, float(R.GRID[i]), v[i][1], c[i][1]
    n, s, a, b = judge(base)
    say(f"\nREGLAGE (fausses alertes de l'application : {100 * now:.1f} %)\n  {'application':38s} note {100 * n:5.1f} | temps x1.0 | "
        f"trouve {100 * a:.0f} % (videos), {100 * b:.0f} % (extraits)")
    got = {}
    for name in EXPERTS:
        for g in GATES:
            n, s, a, b = judge(recipe(name, g))
            cost, part = load(V, name, g)
            got[name, g] = n, cost
            say(f"  {name + f', doute {g:.2f}':38s} note {100 * n:5.1f} | temps x{cost / ref:.1f} ({100 * part:.0f} % au gros modele) | "
                f"seuil {s:.2f} : trouve {100 * a:.0f} % (videos), {100 * b:.0f} % (extraits)")
    top = max(n for n, _ in got.values())
    name, gate = min((k for k in got if got[k][0] >= top - 0.02), key=lambda k: (got[k][1], -got[k][0]))
    y, N = near
    right = {d: (duo(N, EXPERTS[name], gate, d)[0].argmax(1) == y).mean() for d in DOUBTS}
    doubt = min(d for d in DOUBTS if right[d] >= max(right.values()) - 0.01)
    say("\nAutres actions, videos de pres de reglage : " + ", ".join(f"doute {d} : {100 * r:.1f} %" for d, r in right.items()))
    _, seuil, _, _ = judge(recipe(name, gate, doubt))
    cost, part = load(V, name, gate, doubt)
    say(f"\nCHOISI SUR LE REGLAGE : gros modele ({name}), doute telephone {gate:.2f}, doute general {doubt}, seuil {seuil:.2f} | "
        f"temps x{cost / ref:.1f}, {100 * part:.0f} % des extraits au gros modele")
    return name, gate, doubt, seuil


def main(entree, work, out, limit=None, teacher=None):
    log = open(out / "duo.txt", "w")

    def say(*a):
        print(*a, flush=True)
        print(*a, file=log, flush=True)
    find = lambda slug, name: next(p for p in sorted(entree.rglob(name)) if slug in str(p))
    R.student()                                                  # l'application d'aujourd'hui comme reference
    R.VIEWS = VIEWS
    clips, near = clips_with_teacher(entree), {p: close_clips(entree, p) for p in ("reglage", "test")}
    say({p: (len(clips[p][0]), len(near[p][0])) for p in clips}, "extraits communs (reglage, test), et de pres")
    big = Big(find("professeur", "professeur.pt"), teacher)
    model = R.All({"N": A.ActionModel(tuned=find("actions-3", "mvit_actions.pt")),
                   "G": A.ActionModel(tuned=find("gros-plan", "mvit_gros_plan.pt")), "T": big})
    V = R.watch(model, json.loads(gzip.decompress(M.JOBS.read_bytes()))[:limit], work, say)
    (out / "avis.json").write_text(json.dumps({p: [dict(vrai=t, avis={k: x.round(3).tolist() for k, x in raw.items()})
                                                   for t, raw in v] for p, v in V.items()}))
    name, gate, doubt, seuil = choose(V["reglage"], clips["reglage"], near["reglage"], say)
    r = recipe(name, gate, doubt)
    for p in V:
        M.table({M.VERSIONS[0]: R.video_counts(V[p], "application", [R.NOW])[R.NOW], M.VERSIONS[1]: R.video_counts(V[p], r, [seuil])[seuil]},
                say, f"VIDEOS ENTIERES, {p.upper()} : application -> petit et gros modele")
    rows, P = clips["test"]
    say("\nEXTRAITS DE TEST, cameras")
    for title, q, s in (("application", R.mix(P, "application"), R.NOW), ("petit et gros modele", r(P)[0], seuil)):
        res, fa, alert = G.rates(q, rows, s)
        say(f"  {title:22s} note {100 * R.curve([R.clip_rates(q, rows, x) for x in R.GRID]):.1f} | telephone "
            f"{100 * res[A.PHONE][0]:.0f} % / juste {100 * res[A.PHONE][1]:.0f} % | lecture {100 * res['lire'][0]:.0f} % / juste "
            f"{100 * res['lire'][1]:.0f} % | fausses alertes {100 * alert:.0f} %")
    y, N = near["test"]
    a, b = N["Nc"].argmax(1) == y, r(N)[0].argmax(1) == y
    say(f"\nDE PRES, TEST ({len(y)} videos) : petit modele seul {100 * a.mean():.1f} % -> petit et gros {100 * b.mean():.1f} %")
    for i, c in enumerate(C):
        if (y == i).any():
            say(f"  {A.NAMES[c]:24s} {100 * a[y == i].mean():.0f} % -> {100 * b[y == i].mean():.0f} %")
    try:
        n, d, same = big.light()
        say(f"\nVersion allegee (8 bits), {n} extraits : telephone, ecart moyen {d.mean():.3f}, maximum {d.max():.3f} ; "
            f"meme action en tete {100 * same:.0f} %")
    except Exception as e:                                       # la mesure principale est deja ecrite
        say("version allegee non verifiee :", repr(e))
    say("\nfini")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entree", type=pathlib.Path, required=True)
    ap.add_argument("--sortie", type=pathlib.Path, default=ROOT / "outputs")
    ap.add_argument("--travail", type=pathlib.Path, default=pathlib.Path("/tmp/mesure"))
    ap.add_argument("--videos", type=int)
    a = ap.parse_args()
    a.travail.mkdir(parents=True, exist_ok=True), a.sortie.mkdir(parents=True, exist_ok=True)
    main(a.entree, a.travail, a.sortie, a.videos)

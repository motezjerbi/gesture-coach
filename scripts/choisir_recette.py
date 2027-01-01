"""Choisit comment combiner les modeles et les cadrages, puis mesure ce choix une seule fois sur le test.

    python scripts/choisir_recette.py --entree /kaggle/input --sortie /kaggle/working

Prevu pour Kaggle (python scripts/kaggle_gpu.py envoyer recette). Chaque avis (modele, cadrage) est calcule une fois sur
les 71 videos entieres ; toutes les combinaisons s'en deduisent.
Regles fixees avant la mesure, sur le REGLAGE seulement (videos entieres et extraits, a poids egal) :
- note d'une recette : moments au telephone trouves, en moyenne quand 4 a 10 % des autres moments sont pris a tort ;
- on garde la recette la moins lente parmi celles a moins de 2 points de la meilleure ;
- son seuil est le plus bas qui ne donne pas plus de fausses alertes que l'application actuelle.

    python scripts/choisir_recette.py --relire outputs/recette/avis.json     # quelques secondes, sans carte graphique
Cherche combien de gros plans on peut eviter quand l'image large exclut le telephone, sans perdre plus d'un point.
"""
import argparse, gzip, json, pathlib, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src import actions as A
from scripts import mesurer_videos as M, train_gpu as G

C, N = G.CLASSES, len(G.CLASSES)
# avis : (modele, cadrage). A : actuel ; N : nouveau (modele3) ; G : deuxieme modele, gros plan
VIEWS = {"A": ("A", "haut"), "Nc": ("N", "corps"), "Nh": ("N", "haut"), "Ng": ("N", "gros_plan"), "G": ("G", "gros_plan")}
# recette : (avis pour tout, avis reunis pour le telephone)
RECIPES = {"actuel": ("A", ["A"]), "nouveau, image large": ("Nc", ["Nc"]), "nouveau, buste": ("Nh", ["Nh"]),
           "nouveau, tel. en gros plan": ("Nc", ["Ng"]), "nouveau, tel. large et gros plan": ("Nc", ["Nc", "Ng"]),
           "nouveau, tel. buste et gros plan": ("Nh", ["Nh", "Ng"]),
           "nouveau, tel. avec actuel": ("Nc", ["Ng", "A"]), "nouveau, tel. deux gros plans": ("Nc", ["Ng", "G"]),
           "nouveau, tel. trois avis": ("Nc", ["Ng", "A", "G"])}
GRID = np.arange(0.10, 0.96, 0.01).round(2)
TARGETS = np.arange(0.04, 0.101, 0.01)
NOW = M.NOW
BASE, GATE = "actuel", {}     # recette de l'application, et {recette: doute minimal de l'image large pour un gros plan}


def student():
    """Apres l'entrainement par le professeur : l'application d'aujourd'hui (trois calculs) contre l'eleve (S), seul."""
    global VIEWS, RECIPES, NOW, BASE, GATE
    VIEWS = {"Nc": ("N", "corps"), "Ng": ("N", "gros_plan"), "G": ("G", "gros_plan"),
             "Sc": ("S", "corps"), "Sh": ("S", "haut"), "Sg": ("S", "gros_plan")}
    BASE, NOW = "application", A.TOGETHER_PHONE
    GATE = {BASE: A.TOGETHER_FROM}
    RECIPES = {BASE: ("Nc", ["Ng", "G"]), "eleve, image large": ("Sc", ["Sc"]), "eleve, buste": ("Sh", ["Sh"]),
               "eleve, tel. en gros plan": ("Sc", ["Sg"]), "eleve, tel. large et gros plan": ("Sc", ["Sc", "Sg"]),
               "eleve, tel. large et buste": ("Sc", ["Sc", "Sh"]), "eleve, tel. buste et gros plan": ("Sh", ["Sh", "Sg"])}


def mix(P, recipe):
    if callable(recipe):
        return recipe(P)[0]
    base, experts = RECIPES[recipe]
    if experts == [base]:
        return np.asarray(P[base])          # un seul avis : exactement ce que fait l'application
    Q = A.add_phone(P[base], [P[e] for e in experts], C)
    if recipe in GATE:
        return np.where(A.merge_phone(P[base], C)[0][:, -1:] >= GATE[recipe], Q, P[base])
    return Q


def cost(recipe):
    base, experts = RECIPES[recipe]
    return len({base, *experts})


class All:
    """Tient lieu de modele : meme suivi, et tous les avis cote a cote pour chaque extrait."""
    tuned, head_camera, phone_threshold = True, (None, None, C, None), NOW

    def __init__(self, models):
        self.models = models

    def detect(self, img):
        return next(iter(self.models.values())).detect(img)

    def judge(self, frames, boxes):
        out = []
        for m, view in VIEWS.values():
            net = self.models[m]
            out.append(net.classify(net.embed([A.crop_clip(frames, A.VIEWS[view](b)) for b in boxes]), camera=True))
        return np.concatenate(out, 1)


def split(x):
    return {k: x[:, i * N:(i + 1) * N] for i, k in enumerate(VIEWS)}


def video_counts(V, recipe, seuils):
    """{seuil: [compteurs par video]} ; V : [(vrai, avis bruts)]."""
    ready = [[(real[p], A.smooth(mix(split(x), recipe))) for p, x in raw.items()] for real, raw in V]
    return {s: [M.counts([(t, [n[0] for n in A.name_rows(ps, C, phone=s)]) for t, ps in v]) for v in ready] for s in seuils}


def video_rates(L):
    c = M.totals(L)
    return c["faux"] / max(c["faux_n"], 1), c["tel"] / max(c["tel_n"], 1)


def clip_rates(P, rows, s):
    res, fa, _ = G.rates(P, rows, s)
    return fa, res[A.PHONE][0]


def curve(points):
    """Telephones trouves, en moyenne sur TARGETS ; points : [(fausses alertes, trouves)] pour chaque seuil."""
    best = [max([t for f, t in points if f <= x], default=0.0) for x in TARGETS]
    return float(np.mean(best))


def load_clips(entree):
    """{partie: (lignes, {avis: probabilites})}, extraits calcules pendant les entrainements, remis dans le meme ordre."""
    old, new = (np.load(next(p for p in sorted(entree.rglob("predictions.npz")) if k in str(p))) for k in ("gros-plan", "actions-3"))
    out = {}
    for part, key in (("reglage", "rows_reglage"), ("test", "rows")):
        ro, rn = json.loads(str(old[key])), json.loads(str(new[key]))
        at = {(r["f"], r["label"], r.get("start")): i for i, r in enumerate(ro)}
        keep = [(at[k], i) for i, r in enumerate(rn) if (k := (r["f"], r["label"], r.get("start"))) in at]
        assert len(keep) == len(ro), f"extraits differents : {len(keep)} communs sur {len(ro)}"
        i, j = map(list, zip(*keep))
        pre = "reglage_" if part == "reglage" else ""
        out[part] = [rn[k] for k in j], {"A": old[f"premier_{part}"][i], "G": old[f"gros_plan_{part}"][i],
                                         "Nc": new[pre + "corps"][j], "Nh": new[pre + "haut"][j], "Ng": new[pre + "gros_plan"][j]}
    return out


def align(rows, T, part):
    """{cadrage: probabilites} d'un autre entrainement (predictions.npz), remis dans l'ordre de rows, et lignes trouvees."""
    at = {(r["f"], r["label"], r.get("start")): i for i, r in enumerate(json.loads(str(T["rows_reglage" if part == "reglage" else "rows"])))}
    i, j = map(list, zip(*[(i, at[k]) for i, r in enumerate(rows) if (k := (r["f"], r["label"], r.get("start"))) in at]))
    return i, {v: T[("reglage_" if part == "reglage" else "") + v][j] for v in ("corps", "haut", "gros_plan")}


def decide(V, clips, say):
    rows, P = clips
    now = np.mean([video_rates(video_counts(V, BASE, [NOW])[NOW])[0], clip_rates(mix(P, BASE), rows, NOW)[0]])
    say(f"\nREGLAGE : note de chaque recette (fausses alertes actuelles : {100 * now:.1f} %)")
    note, seuil = {}, {}
    for r in RECIPES:
        vc, Q = video_counts(V, r, GRID), mix(P, r)
        v, c = [video_rates(vc[s]) for s in GRID], [clip_rates(Q, rows, s) for s in GRID]
        note[r] = (curve(v) + curve(c)) / 2
        ok = [i for i in range(len(GRID)) if (v[i][0] + c[i][0]) / 2 <= now + 1e-9]
        i = min(ok) if ok else len(GRID) - 1
        seuil[r] = float(GRID[i])
        say(f"  {r:34s} note {100 * note[r]:5.1f} | videos {100 * curve(v):5.1f} | extraits {100 * curve(c):5.1f} | "
            f"{cost(r)} calcul(s) | au seuil {seuil[r]:.2f} : trouve {100 * v[i][1]:.0f} % (videos), {100 * c[i][1]:.0f} % (extraits)")
    top = max(note.values())
    pick = min((r for r in RECIPES if note[r] >= top - 0.02), key=lambda r: (cost(r), -note[r]))
    say(f"\nCHOISI SUR LE REGLAGE : {pick}, seuil {seuil[pick]:.2f}")
    return pick, seuil[pick]


GATES = (0, 0.01, 0.02, 0.05, 0.10)


def gates(path, recipe="nouveau, tel. deux gros plans", seuil=A.TOGETHER_PHONE):
    """Vitesse : pas de gros plan quand l'image large donne moins de g au telephone. g choisi sur le reglage."""
    V = {p: [(v["vrai"], {k: np.array(x) for k, x in v["avis"].items()}) for v in vs]
         for p, vs in json.loads(pathlib.Path(path).read_text()).items()}
    out = {}
    for p, vs in V.items():
        print(f"\n{p.upper()}, seuil {seuil:.2f}")
        for g in GATES:
            L, near, n = [], 0, 0
            for real, raw in vs:
                rows = []
                for k, x in raw.items():
                    P = split(x)
                    see = A.merge_phone(P["Nc"], C)[0][:, -1] >= g
                    near, n = near + see.sum(), n + len(see)
                    ps = np.where(see[:, None], mix(P, recipe), P["Nc"])
                    rows.append((real[k], [r[0] for r in A.name_rows(A.smooth(ps), C, phone=seuil)]))
                L.append(M.counts(rows))
            fa, tel = video_rates(L)
            out[p, g] = tel, fa, near / max(n, 1)
            print(f"  gros plan des {g:.2f} : telephone trouve {100 * tel:.1f} %, pris a tort {100 * fa:.1f} %, "
                  f"gros plans calcules {100 * out[p, g][2]:.0f} %")
    ref = out["reglage", 0]
    pick = max(g for g in GATES if out["reglage", g][0] >= ref[0] - 0.01 and out["reglage", g][1] <= ref[1] + 0.001)
    print(f"\nCHOISI SUR LE REGLAGE : {pick:.2f}")
    reading(V, recipe, seuil, pick)
    return pick


def reading(V, recipe, seuil, gate):
    """Lecture : ou part-elle quand les gros plans parlent de telephone ? Et si l'image large, sure d'une lecture
    (0,5 ou plus), gardait le dernier mot ? Reglage : une seule personne lit, donc a confirmer sur d'autres videos."""
    for p, vs in V.items():
        if not any("lire" in t for real, _ in vs for t in real.values()):
            continue
        seen = np.concatenate([x[np.array(real[k]) == "lire"] for real, raw in vs for k, x in raw.items()])
        P, L = split(seen), C.index("lire")
        phone = lambda q: 100 * np.mean(A.merge_phone(q, C)[0][:, -1]) if len(q) else 0
        print(f"\nLECTURE, {p.upper()}, {len(seen)} moments : image large, lecture {100 * P['Nc'][:, L].mean():.0f} %, telephone "
              f"{phone(P['Nc']):.0f} % ; gros plans, telephone {phone(P['Ng']):.0f} % (nouveau) et {phone(P['G']):.0f} % (deuxieme)")
        for name, protect in (("gros plans seuls juges", 9), ("lecture protegee", 0.5)):
            R, said = [], {}
            for real, raw in vs:
                rows = []
                for k, x in raw.items():
                    P = split(x)
                    use = (A.merge_phone(P["Nc"], C)[0][:, -1] >= gate) & (P["Nc"][:, L] < protect)
                    d = [r[0] for r in A.name_rows(A.smooth(np.where(use[:, None], mix(P, recipe), P["Nc"])), C, phone=seuil)]
                    rows.append((real[k], d))
                    for t, y in zip(real[k], d):
                        if t == "lire":
                            said[y] = said.get(y, 0) + 1
                R.append(M.counts(rows))
            c, (fa, tel) = M.totals(R), video_rates(R)
            print(f"  {name:24s} lecture trouvee {c['lire']}/{c['lire_n']}, prise a tort {c['fl']}/{c['fl_n']} | telephone trouve "
                  f"{100 * tel:.1f} %, pris a tort {100 * fa:.1f} % | lecteurs annonces : {said}")


def compare_teacher(path, entree, out):
    """Le professeur voit-il mieux que l'application, sur les memes extraits ? Regle fixee avant : il vaut la peine
    d'instruire un petit modele s'il gagne au moins 5 points de note sur le reglage. Le test ne sert qu'a verifier."""
    log = open(out / "professeur.txt", "w")

    def say(*a):
        print(*a, flush=True)
        print(*a, file=log, flush=True)
    T, data = np.load(path), {}
    for part, (rows, P) in load_clips(entree).items():
        i, t = align(rows, T, part)
        c, h, g = t["corps"], t["haut"], t["gros_plan"]
        P = {k: v[i] for k, v in P.items()}
        see = A.merge_phone(P["Nc"], C)[0][:, -1] >= A.TOGETHER_FROM
        app = np.where(see[:, None], mix(P, "nouveau, tel. deux gros plans"), P["Nc"])
        say(f"{part} : {len(i)} extraits communs sur {len(rows)}")
        data[part] = [rows[k] for k in i], {"application": app, "professeur, image large": c, "professeur, buste": h,
            "professeur, tel. en gros plan": A.add_phone(c, [g], C), "professeur, tel. large et gros plan": A.add_phone(c, [c, g], C)}
    note = {}
    for part, (rows, Q) in data.items():
        y, near = np.array([r["label"] for r in rows]), np.array([r["kind"].startswith("pres") for r in rows])
        say(f"\n{part.upper()}")
        for name, q in Q.items():
            pts = [clip_rates(q, rows, s) for s in GRID]
            note[part, name] = curve(pts)
            read = G.rates(q, rows, A.TOGETHER_PHONE)[0]["lire"]
            close = f" | de pres {100 * (q[near].argmax(1) == [C.index(c) for c in y[near]]).mean():.1f} %" if near.any() else ""
            say(f"  {name:36s} telephone, note {100 * note[part, name]:5.1f} | lecture {100 * read[0]:.0f} % / juste {100 * read[1]:.0f} %{close}")
    pick = max((n for p, n in note if p == "reglage" and n != "application"), key=lambda n: note["reglage", n])
    gain = {p: 100 * (note[p, pick] - note[p, "application"]) for p in data}
    say(f"\nMEILLEUR PROFESSEUR SUR LE REGLAGE : {pick} | gain {gain['reglage']:+.1f} points, et {gain['test']:+.1f} sur le test")
    say("VERDICT : " + ("il vaut la peine d'instruire un petit modele" if gain["reglage"] >= 5 else "gain trop faible, piste a abandonner"))


def watch(model, jobs, work, say):
    """{partie: [(vrai, avis bruts)]} pour chaque video entiere."""
    V, t0 = {"reglage": [], "test": []}, time.time()
    with ThreadPoolExecutor(4) as ex:
        paths = ex.map(lambda x: M.fetch(x[1], work / f"{x[0]}.mp4"), enumerate(jobs))
        for i, (j, path) in enumerate(zip(jobs, paths)):
            if path is None:
                say("video illisible :", j["video"])
                continue
            r = A.analyse(path, model)
            V[j["part"]].append((M.truth(j, r), r["brutes"]))
            path.unlink()
            print(f"video {i + 1}/{len(jobs)}, {len(r['pistes'])} personnes, {(time.time() - t0) / 60:.0f} min", flush=True)
    return V


def main(entree, work, out, limit=None, new=None):
    log = open(out / "recette.txt", "w")

    def say(*a):
        print(*a, flush=True)
        print(*a, file=log, flush=True)
    find = lambda slug, name: next(p for p in sorted(entree.rglob(name)) if slug in str(p))
    files = {} if new else {"A": find("actions-2", "mvit_actions.pt")}
    files |= {"N": find("actions-3", "mvit_actions.pt"), "G": find("gros-plan", "mvit_gros_plan.pt")}
    files |= {"S": new / "mvit_actions.pt"} if new else {}
    print(files, flush=True)
    clips = load_clips(entree)                    # d'abord : une erreur ici arrete tout de suite
    if new:
        T = np.load(new / "predictions.npz")
        for part, (rows, P) in clips.items():
            i, t = align(rows, T, part)
            print(f"{part} : {len(i)} extraits communs sur {len(rows)}", flush=True)
            clips[part] = [rows[k] for k in i], {k: v[i] for k, v in P.items()} | {"Sc": t["corps"], "Sh": t["haut"], "Sg": t["gros_plan"]}
    models = {k: A.ActionModel(tuned=f) for k, f in files.items()}
    assert all(list(m.head_camera[2]) == C for m in models.values())
    model, jobs = All(models), json.loads(gzip.decompress(M.JOBS.read_bytes()))[:limit]
    V = watch(model, jobs, work, say)
    (out / "avis.json").write_text(json.dumps({p: [dict(vrai=t, avis={k: x.round(3).tolist() for k, x in raw.items()})
                                                   for t, raw in v] for p, v in V.items()}))
    pick, seuil = decide(V["reglage"], clips["reglage"], say)
    for title, r, s in (("RECETTE CHOISIE", pick, seuil),):
        for p in V:
            M.table({M.VERSIONS[0]: video_counts(V[p], BASE, [NOW])[NOW], M.VERSIONS[1]: video_counts(V[p], r, [s])[s]},
                    say, f"{title}, videos entieres, {p.upper()} : {BASE} -> nouveau")
    rows, P = clips["test"]
    y, near = np.array([x["label"] for x in rows]), np.array([x["kind"] == "pres_val" for x in rows])
    say("\nEXTRAITS DE TEST")
    for name, Q, s in ((BASE, mix(P, BASE), NOW), (pick, mix(P, pick), seuil)):
        res, fa, alert = G.rates(Q, rows, s)
        say(f"  {name:34s} note {100 * curve([clip_rates(Q, rows, x) for x in GRID]):.1f} | telephone {100 * res[A.PHONE][0]:.0f} % / juste {100 * res[A.PHONE][1]:.0f} % | lecture "
            f"{100 * res['lire'][0]:.0f} % / juste {100 * res['lire'][1]:.0f} % | fausses alertes {100 * alert:.0f} % | "
            f"de pres {100 * (Q[near].argmax(1) == [C.index(c) for c in y[near]]).mean():.1f} %")
    say("\nfini")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entree", type=pathlib.Path, help="dossier contenant les resultats des trois carnets")
    ap.add_argument("--sortie", type=pathlib.Path, default=ROOT / "outputs")
    ap.add_argument("--travail", type=pathlib.Path, default=pathlib.Path("/tmp/mesure"))
    ap.add_argument("--videos", type=int)
    ap.add_argument("--relire", type=pathlib.Path, help="avis.json deja calcule")
    ap.add_argument("--professeur", type=pathlib.Path, help="predictions.npz du professeur, a comparer a l'application")
    ap.add_argument("--eleve", type=pathlib.Path, help="dossier du modele instruit par le professeur, compare a l'application")
    a = ap.parse_args()
    if a.eleve:
        student()
    if a.professeur:
        sys.exit(compare_teacher(a.professeur, a.entree, a.sortie))
    if a.relire:
        sys.exit(0 if gates(a.relire) is not None else 1)
    if not a.entree:
        ap.error("--entree ou --relire")
    a.travail.mkdir(parents=True, exist_ok=True), a.sortie.mkdir(parents=True, exist_ok=True)
    main(a.entree, a.travail, a.sortie, a.videos, a.eleve)

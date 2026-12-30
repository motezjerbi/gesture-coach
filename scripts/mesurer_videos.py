"""Mesure l'application sur 71 videos entieres de 16 s, avec et sans le deuxieme modele (gros plan).

    python scripts/mesurer_videos.py --entree /kaggle/input --sortie /kaggle/working

Prevu pour Kaggle (python scripts/kaggle_gpu.py envoyer mesure) : les deux modeles y sont deja.
26 videos de reglage et 45 de test (cameras et jours jamais vus). Les deux versions passent par le code de
l'application (actions.analyse) et suivent exactement les memes personnes : seul l'avis sur l'action change.
Annotations : MEVA (Kitware / IARPA, https://mevadata.org), licence CC BY 4.0, dans assets/mesure_videos.json.gz.
"""
import argparse, collections, gzip, json, pathlib, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src import actions as A
from scripts import train_camera as TC, train_gpu as G

JOBS = ROOT / "assets/mesure_videos.json.gz"
SECONDS = 16.1
PHONES = ("telephoner", "ecran_telephone", A.PHONE)
VERSIONS = ("premier", "les deux")


def fetch(j, path):
    if not path.exists():
        part = path.with_suffix(".part.mp4")
        for _ in range(3):
            try:
                r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{j['start'] / 30:.3f}", "-i", TC.BUCKET + j["key"],
                                    "-t", str(SECONDS), "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
                                    str(part)], stderr=subprocess.DEVNULL, timeout=300)
            except subprocess.TimeoutExpired:
                continue
            if r.returncode == 0:
                part.replace(path)
                break
    return path if path.exists() else None


class Same:
    """Le modele, avec les personnes trouvees gardees en memoire : les deux versions voient les memes."""

    def __init__(self, model):
        self.model, self.seen, self.k = model, [], 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    def detect(self, img):
        if self.k == len(self.seen):
            self.seen.append(self.model.detect(img))
        self.k += 1
        return self.seen[self.k - 1]


def truth(j, res):
    """{personne: [ce qu'elle fait vraiment, pour chaque intervalle de sa piste]}.

    « ? » : intervalle ignore (debut ou fin d'action, ou voisin non annote d'une personne au telephone)."""
    k = res["taille"][1] / j["size"][0]
    people = {i: {int(t): np.array(b) * k for t, b in v.items()} for i, v in j["boites"].items()}
    boxes, out = {t.id: t for t in res["suivi"].tracks}, {}
    for tid, rows in res["pistes"].items():
        out[tid] = []
        for a, b, *_ in rows:
            fs = range(round(a * A.CLIP_FPS), max(round(b * A.CLIP_FPS), round(a * A.CLIP_FPS) + 1))
            mine = {f: x for f in fs if (x := boxes[tid].box_at(f)) is not None}
            best, lab, near = 0.3, A.OTHER, False
            for i, g in people.items():
                v = [A.iou(x, g[f]) for f, x in mine.items() if f in g]
                acts = j["actions"].get(i, [])
                near |= bool(acts) and any(x > 0.05 for x in v)
                if v and len(v) >= len(fs) / 2 and np.mean(v) > best:
                    best, lab = np.mean(v), A.OTHER
                    for name, s, e in acts:
                        cover = (min(e, b) - max(s, a)) / (b - a)
                        lab = name if cover >= 0.5 else "?" if cover > 0 and lab == A.OTHER else lab
            out[tid].append("?" if best == 0.3 and near else lab)
    return out


def counts(rows):
    """Nombre de reussites et de cas, pour une video : rows = [(vrais, annonces)] par personne."""
    c = collections.Counter()
    for t, d in rows:
        t, d = np.array(t), np.array(d)
        ph, rd, no = np.isin(t, PHONES), t == "lire", np.isin(t, [A.OTHER, "lire"])
        said = np.isin(d, PHONES)
        c.update({"tel": (said & ph).sum(), "tel_n": ph.sum(), "faux": (said & no).sum(), "faux_n": no.sum(),
                  "lire": ((d == "lire") & rd).sum(), "lire_n": rd.sum(),
                  "fl": ((d == "lire") & (t == A.OTHER)).sum(), "fl_n": (t == A.OTHER).sum(),
                  "vus": (said & ph).any(), "vus_n": ph.any(),
                  "alertes": no.all() and said.any(), "alertes_n": no.all()})
    return c


LINES = [("tel", "moments au telephone trouves"), ("faux", "autres moments pris pour du telephone"),
         ("lire", "moments de lecture trouves"), ("fl", "autres moments pris pour de la lecture"),
         ("vus", "personnes au telephone vues"), ("alertes", "personnes signalees a tort (telephone)")]


def table(C, say, title, draws=3000):
    """C : {version: [compteurs de chaque video]}. Intervalles a 95 % en retirant les videos au hasard."""
    n = len(C[VERSIONS[0]])
    say(f"\n{title} ({n} videos)")
    if not n:
        return
    pick = np.random.default_rng(0).integers(n, size=(draws, n))
    for key, name in LINES:
        v = {m: np.array([[c[key], c[key + "_n"]] for c in C[m]], float) for m in VERSIONS}
        rate = {m: x.sum(0) for m, x in v.items()}
        if not rate[VERSIONS[0]][1]:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            d = [v[m][pick].sum(1) for m in VERSIONS]
            lo, hi = np.nanpercentile(100 * (d[1][:, 0] / d[1][:, 1] - d[0][:, 0] / d[0][:, 1]), [2.5, 97.5])
        a, b = (f"{rate[m][0]:.0f}/{rate[m][1]:.0f} = {100 * rate[m][0] / rate[m][1]:.0f} %" for m in VERSIONS)
        say(f"  {name:40s} {a:>17s}  ->  {b:>17s}   ecart {lo:+.0f} a {hi:+.0f}")


def clips(path, say):
    """Extraits deja calcules pendant l'entrainement : le telephone reuni, le reste laisse au premier modele."""
    z = np.load(path)
    say("\nEXTRAITS (telephone trouve | juste | lecture trouvee | fausses alertes | videos de pres)")
    for part, key in (("reglage", "rows_reglage"), ("test", "rows")):
        rows = json.loads(str(z[key]))
        p, q = z[f"premier_{part}"], z[f"gros_plan_{part}"]
        phone, doubt = p[:, [G.CLASSES.index(c) for c in PHONES[:2]]].sum(1), []
        for low in (0.02, 0.05, 0.10):                    # gros plan regarde seulement au-dessus de ce doute
            gate, some = phone >= low, p.astype(float)
            some[gate] = A.add_close(p[gate], q[gate], G.CLASSES)
            doubt.append((f"  doute {low} ({100 * gate.mean():.0f} %)", some, .5))
        lab = np.array([A.PHONE if r["label"] in PHONES else r["label"] for r in rows])
        near = np.array([r["kind"].startswith("pres") for r in rows])
        for name, P, s in (("premier", p, .6), ("tout reuni", G.together(p, q), .5),
                           ("telephone reuni", A.add_close(p, q, G.CLASSES), .5), *doubt):
            res, _, alert = G.rates(P, rows, s)
            close = f"{100 * (G.decisions(P, s) == lab)[near].mean():.0f} %" if near.any() else "-"
            say(f"  {part:8s}{name:22s} {100 * res[A.PHONE][0]:.0f} % | {100 * res[A.PHONE][1]:.0f} % | "
                f"{100 * res['lire'][0]:.0f} % | {100 * alert:.0f} % | {close}")


def main(first, close, preds, work, out, limit=None):
    log = open(out / "mesure.txt", "w")

    def say(*a):
        print(*a, flush=True)
        print(*a, file=log, flush=True)
    if preds:
        clips(preds, say)
    jobs = json.loads(gzip.decompress(JOBS.read_bytes()))[:limit]
    model = A.ActionModel(tuned=first, close=close)
    print("calcul sur", model.device, flush=True)
    full = model.close, model.phone_threshold
    alone = (None, A.torch.load(first, map_location="cpu", weights_only=True)["seuil_telephone"])
    C = {p: {m: [] for m in VERSIONS} for p in ("reglage", "test")}
    spent, keep, t0 = collections.Counter(), [], time.time()
    with ThreadPoolExecutor(4) as ex:
        paths = ex.map(lambda x: fetch(x[1], work / f"{x[0]}.mp4"), enumerate(jobs))
        for i, (j, path) in enumerate(zip(jobs, paths)):
            if path is None:
                say("video illisible :", j["video"])
                continue
            same = Same(model)
            for m, (net, seuil) in zip(VERSIONS, (alone, full)):
                model.close, model.phone_threshold, same.k = net, seuil, 0
                t = time.time()
                r = A.analyse(path, same)
                spent[m] += time.time() - t
                if m == VERSIONS[0]:
                    real = truth(j, r)
                got = {p: [x[2] for x in v] for p, v in r["pistes"].items()}
                C[j["part"]][m].append(counts([(real[p], got[p]) for p in got]))
                keep.append(dict(video=i, version=m, vrai=real, annonce=got))
            path.unlink()
            print(f"video {i + 1}/{len(jobs)}, {len(r['pistes'])} personnes, {(time.time() - t0) / 60:.0f} min", flush=True)
    (out / "mesure.json").write_text(json.dumps(keep))
    say("\nVIDEOS ENTIERES : premier modele seul  ->  les deux modeles")
    for p, title in (("reglage", "REGLAGE"), ("test", "TEST")):
        table(C[p], say, title)
    say("\nfini")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entree", type=pathlib.Path, default=ROOT / "models", help="dossier ou chercher les deux modeles")
    ap.add_argument("--sortie", type=pathlib.Path, default=ROOT / "outputs")
    ap.add_argument("--travail", type=pathlib.Path, default=pathlib.Path("/tmp/mesure"))
    ap.add_argument("--videos", type=int, help="seulement les premieres videos")
    a = ap.parse_args()
    close = next(iter(sorted(a.entree.rglob("mvit_gros_plan.pt"))), None)
    first = next((f for f in sorted(a.entree.rglob("mvit_actions.pt"), reverse=True)), None)
    if not (first and close):
        sys.exit(f"ARRET : modeles introuvables dans {a.entree} (premier : {first}, gros plan : {close}).")
    print("modeles :", first, "|", close, flush=True)
    a.travail.mkdir(parents=True, exist_ok=True), a.sortie.mkdir(parents=True, exist_ok=True)
    preds = close.with_name("predictions.npz")
    main(first, close, preds if preds.exists() else None, a.travail, a.sortie, a.videos)

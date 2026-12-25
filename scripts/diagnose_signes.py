"""Pourquoi certains signes sont presque toujours rates ? Diagnostic court, un bloc par signe.

Pour chaque signe :
  - videos : nombre de videos train / val / test extraites, et videos perdues a l'extraction
    (main absente ou coupee, epaules absentes...) ;
  - variantes : les mots ASL Citizen regroupes sous ce nom (ex. GONE1 et GONE2 = deux gestes
    differents appris comme un seul signe) ;
  - appris ? : precision du modele sur les videos d'ENTRAINEMENT du signe. Basse aussi a
    l'entrainement -> le modele n'arrive pas a l'apprendre (variantes, donnees) ; haute a
    l'entrainement mais basse en test -> les signeurs de test le font autrement ;
  - test : ce que le modele propose a la place ;
  - plus proche voisin : pour chaque video test, le signe de la video d'entrainement la plus
    ressemblante (memes caracteristiques que le modele). Si c'est souvent un autre signe, les
    deux signes se ressemblent vraiment dans les donnees (confusion « honnete ») ;
  - qualite : duree mediane et part des images avec l'autre main, train contre test.

Usage (2 a 5 min) :
  python scripts/diagnose_signes.py --signes gone,university,videophone,zoomoff,pretend,sink
"""
import argparse, json, pathlib, sys, zipfile
from collections import Counter
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from src import app_logic as al
from src.features import hand_features
from src.recognizer import trim, _finish, SYNONYMS
from asl_citizen import OUT, OUT2, read_splits, match, norm_gloss


def files_by_split(root, sign):
    d = root / sign
    out = {"train": [], "val": [], "test": []}
    for f in sorted(d.glob("*.npy")) if d.exists() else []:
        out.setdefault(f.name.split("__")[0], []).append(f)
    return out


def embed(rec, seq):
    """Caracteristiques du modele (32 instants, normalisees), aplaties : pour le plus proche voisin."""
    f = hand_features(trim(seq[:, :rec.n_points]))
    return ((_finish(f, rec.motion) - rec.mu) / rec.sd).ravel()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--signes", default="gone,university,videophone,zoomoff,pretend,sink")
    ap.add_argument("--zip", default="~/asl_citizen/ASL_Citizen.zip")
    args = ap.parse_args()
    signs = [s.strip() for s in args.signes.split(",") if s.strip()]

    rec = al.load_recognizer()
    if rec is None:
        sys.exit("lancez d'abord scripts/train_recognizer.py")
    root = OUT2 if al.recognition_format(rec) == "deux_mains" else OUT
    print(f"modele : {len(rec.signs)} signes, {rec.n_points} points ; videos : {root.name}")

    # variantes et videos perdues
    glosses = {}
    zp = pathlib.Path(args.zip).expanduser()
    if zp.exists():
        with zipfile.ZipFile(zp) as z:
            rows = read_splits(z)
        for r in match(rows, signs):
            glosses.setdefault(r["sign"], Counter())[(r["gloss"], r["split"])] += 1
    lost = {}
    done = root / "_faits.jsonl"
    if done.exists():
        for l in done.read_text().splitlines():
            if l.strip():
                d = json.loads(l)
                if d["status"] != "ok" and d["sign"] in signs:
                    lost.setdefault(d["sign"], Counter())[d["status"]] += 1

    # base du plus proche voisin : toutes les videos d'entrainement (train + val) de tous les signes
    base, base_lab = [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for sp in ("train", "val"):
            for f in files_by_split(root, d.name)[sp]:
                s = np.load(f)
                if len(s) >= 6:
                    base.append(embed(rec, s)); base_lab.append(d.name)
    base = np.stack(base)

    for s in signs:
        fs = files_by_split(root, s)
        target = SYNONYMS.get(s, s) if SYNONYMS.get(s, s) in rec.signs else s
        print(f"\n=== {s}")
        if target not in rec.signs:
            print("  pas dans le modele"); continue
        g = glosses.get(s)
        if g:
            var = Counter()
            for (gl, sp), n in g.items():
                var[gl] += n
            print("  variantes ASL Citizen : " + ", ".join(f"{gl} ({n} videos)" for gl, n in var.most_common()))
        print(f"  videos : train {len(fs['train'])}, val {len(fs['val'])}, test {len(fs['test'])}"
              + (" ; perdues a l'extraction : " + ", ".join(f"{k} {n}" for k, n in lost[s].items()) if s in lost else ""))
        tr = [np.load(f) for f in fs["train"] + fs["val"]]
        te = [np.load(f) for f in fs["test"]]
        tr, te = [x for x in tr if len(x) >= 6], [x for x in te if len(x) >= 6]
        if tr:
            print(f"  appris ? bon signe sur ses videos d'entrainement : "
                  f"{sum(rec.predict(x)[0][0][0] == target for x in tr)}/{len(tr)}")
        if te:
            preds = Counter(rec.predict(x)[0][0][0] for x in te)
            print(f"  test : bon signe {preds.get(target, 0)}/{len(te)} ; propose a la place : "
                  + ", ".join(f"{k} {n}" for k, n in preds.most_common() if k != target)[:200])
            nn = Counter()
            for x in te:
                d = np.linalg.norm(base - embed(rec, x), axis=1)
                nn[base_lab[int(np.argmin(d))]] += 1
            print(f"  plus proche video d'entrainement : du meme signe {nn.get(s, 0)}/{len(te)} ; sinon : "
                  + ", ".join(f"{k} {n}" for k, n in nn.most_common() if k != s)[:200])
        def q(xs):
            if not xs:
                return "-"
            txt = f"duree {np.median([len(x) for x in xs]):.0f} images"
            if xs[0].shape[1] >= 26:
                seen = [np.mean(np.abs(x[:, 24, :2] - (0.0, 1.5)).sum(1) > 1e-6) for x in xs]
                txt += f", autre main {100 * np.median(seen):.0f} %"
            return txt
        print(f"  qualite : entrainement {q(tr)} | test {q(te)}")

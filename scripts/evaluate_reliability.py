"""Mesure la fiabilite du coach (phase 4) sur plusieurs signes.

Pour chaque signe : 20 % des natifs (tires au hasard) sont mis de cote ; le coach est
construit sur les autres. On mesure ensuite :
  - natifs mis de cote       : % classes 'faute' (garantie : <= 5 %), 'incertain', 'abstention' ;
  - fautes (severite moyenne et maximale) : % detectees ('faute'), et 'faute ou incertain' ;
  - nuisances (vitesse, images perdues, camera...) : % de fausses 'fautes' (doit rester ~5 %) ;
  - captures degradees (bruit fort) : % d'abstentions.

Usage :
  python scripts/evaluate_reliability.py --signs bye,bird,... [--scorer v2|v3|ens] [--emplacement]
Sortie : outputs/fiabilite.md
"""
import argparse, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.scorers import canonical
from src.manifold import ManifoldScorer, FingerManifoldScorer
from src.reliability import ReliableCoach
from src.benchmark import away_sign
from src import degradations as dg

ap = argparse.ArgumentParser()
ap.add_argument("--signs", default="bye")
ap.add_argument("--scorer", default="v2", choices=["v2", "v3", "ens"])
ap.add_argument("--encodeur", default=str(ROOT / "models/encodeur.pt"))
ap.add_argument("--emplacement", action="store_true")
ap.add_argument("--max-refs", type=int, default=60)
ap.add_argument("--sans-decoupe", action="store_true", help="desactive le decoupage de la partie active")
ap.add_argument("--alpha", type=float, default=0.10)
args = ap.parse_args()

FAULTS = {"flexion_index": 45, "flexion_majeur": 45, "flexion_pouce": 45, "rotation_main": 30,
          "tremblement": 0.1, "geste_trop_petit": 0.6, "hesitation": 0.4, "inacheve": 0.4}
NUIS = {"vitesse": 1.5, "images_perdues": 0.3, "camera_penchee": 20, "bruit_capteur": 0.01, "echelle": 1.2}
CAPTURE = {"bruit_fort (0,04)": ("bruit_capteur", 0.04), "bruit_tres_fort (0,08)": ("bruit_capteur", 0.08)}


def make_scorer():
    if args.scorer in ("v2", "v3"):
        cls = FingerManifoldScorer if args.scorer == "v3" else ManifoldScorer
        return cls(trim=not args.sans_decoupe)
    from src.encoder import EnsembleScorer, load
    return EnsembleScorer(load(args.encodeur), trim=not args.sans_decoupe)


def load_sign(sign):
    npz = np.load(ROOT / f"data/processed/{sign}.npz")
    data = {k: npz[k] for k in npz}
    if args.emplacement:
        from src.preprocessing import with_location
        loc = np.load(ROOT / f"data/processed/{sign}_loc.npz")
        data = {k: with_location(v, loc[k]) for k, v in data.items()}
    return {k: canonical(v) for k, v in data.items()}


rows = {}            # categorie -> liste de statuts
def add(cat, st):
    rows.setdefault(cat, []).append(st)

for sign in [s for s in args.signs.split(",") if s]:
    t = time.time()
    data = load_sign(sign)
    rng = np.random.default_rng(0)
    keys = list(rng.permutation(list(data)))
    n_test = max(3, len(keys) // 5)
    tests = {k: data[k] for k in keys[:n_test]}
    refs = {k: data[k] for k in keys[n_test:n_test + args.max_refs]}
    coach = ReliableCoach(make_scorer(), alpha=args.alpha).fit(refs)
    for i, (k, g) in enumerate(tests.items()):
        add("natifs mis de cote", coach.judge(g)["statut"])
        if not coach.scorer.can_judge(g)[0]:
            continue                       # geste inutilisable : pas de faute a y ajouter
        for name, sev in FAULTS.items():
            fn, kw, *_ = dg.CATALOG[name]
            kw = dict(kw)
            if fn is dg.finger_flexion:
                kw["sign"] = away_sign(g, refs, kw["finger"])
            add(f"faute : {name}", coach.judge(fn(g, sev, i, **kw))["statut"])
        for name, sev in NUIS.items():
            add(f"nuisance : {name}", coach.judge(dg.apply(name, g, sev, rng=i))["statut"])
        for cat, (name, sev) in CAPTURE.items():
            add(f"capture : {cat}", coach.judge(dg.apply(name, g, sev, rng=i))["statut"])
    print(f"{sign:12s} {len(tests)} natifs de test, {len(refs)} references, {time.time() - t:.0f} s")

pct = lambda l, s: 100 * np.mean([x in s for x in l])
lines = [f"Scoreur : {args.scorer}{' (sans decoupe)' if args.sans_decoupe else ''}, alpha = {args.alpha:.0%} (faute si p <= {args.alpha/2:.0%}, "
         f"incertain si p <= {2*args.alpha:.0%})", "",
         "| categorie | n | faute % | faute ou incertain % | incertain % | abstention % | conforme % |",
         "|---|---|---|---|---|---|---|"]
for cat, l in rows.items():
    lines.append(f"| {cat} | {len(l)} | {pct(l, {'faute'}):.0f} | {pct(l, {'faute', 'incertain'}):.0f} | "
                 f"{pct(l, {'incertain'}):.0f} | {pct(l, {'abstention'}):.0f} | {pct(l, {'conforme'}):.0f} |")
md = "\n".join(lines)
print("\n" + md)
out = ROOT / "outputs"; out.mkdir(exist_ok=True)
tag = args.scorer + ("_sans_decoupe" if args.sans_decoupe else "")
(out / f"fiabilite_{tag}.md").write_text(md + "\n")

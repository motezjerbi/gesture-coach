"""Le juge (conforme / incertain / faute) est-il trop severe sur de vraies videos webcam ?

Mesure sur les signeurs « test » d'ASL Citizen (jamais utilises comme modeles), pour chaque signe :
  - bons gestes : part classee « faute » (promis : au plus ~5 %), « incertain », « conforme » ;
  - vraies fautes ajoutees a ces memes videos (doigt plie, main tournee, hesitation, geste
    trop petit) : part encore signalee (faute ou incertain).
Trois versions du juge : modeles Kaggle seuls (non), Kaggle + signeurs webcam train/val (mixte),
signeurs webcam seuls (seul).

Usage (apres scripts/asl_citizen.py --extraire) :
  python scripts/evaluate_judge_citizen.py                 # tous les signes (~1 h)
  python scripts/evaluate_judge_citizen.py --max-signes 15 # plus rapide
"""
import argparse, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src import app_logic as al

FAULTS = [("flexion_index", 45), ("flexion_majeur", 45), ("rotation_main", 30),
          ("hesitation", None), ("geste_trop_petit", None)]

ap = argparse.ArgumentParser()
ap.add_argument("--max-signes", type=int, default=None)
ap.add_argument("--nouveaux", action="store_true", help="signes presents seulement dans ASL Citizen")
ap.add_argument("--versions", default="non,mixte,seul",
                help="juges a comparer ; ajouter +aspects pour le controle par aspect, ex. seul,seul+aspects")
args = ap.parse_args()

base = al.list_signs()
signs = ([s for s in al.list_signs(citizen=True) if s not in base] if args.nouveaux
         else [s for s in base if (al.CITIZEN / s).exists()])
signs = [s for s in signs if al.load_citizen(s, ("test",))][:args.max_signes]
print(f"{len(signs)} signes avec des videos webcam de test")
versions = args.versions.split(",")
good = {v: {"faute": 0, "incertain": 0, "conforme": 0, "abstention": 0} for v in versions}
found = {v: {f: [0, 0] for f, _ in FAULTS} for v in versions}
t0 = time.time()
for i, sign in enumerate(signs):
    tests = list(al.load_citizen(sign, ("test",)).values())
    for v in versions:
        pack = al.build_coach(sign, citizen=v.split("+")[0], aspects=v.endswith("+aspects"))
        coach = pack["coach"]
        for k, g in enumerate(tests):
            good[v][coach.judge(g)["statut"]] += 1
            for f, sev in FAULTS:
                sevs, _ = al.severities(f)
                bad = al.degrade(g, f, sev if sev is not None else sevs[len(sevs) // 2],
                                 coach.scorer.refs, rng=k)
                st = coach.judge(bad)["statut"]
                if st != "abstention":
                    found[v][f][0] += st in ("faute", "incertain"); found[v][f][1] += 1
    el = time.time() - t0
    print(f"  {i + 1}/{len(signs)} {sign} ({len(tests)} videos test), reste ~{el / (i + 1) * (len(signs) - i - 1) / 60:.0f} min", flush=True)

print("\nBONS GESTES (signeurs webcam jamais vus)")
for v in versions:
    n = sum(good[v].values()) or 1
    print(f"  {v:13s} : faute {100 * good[v]['faute'] / n:4.1f} %, incertain {100 * good[v]['incertain'] / n:4.1f} %, "
          f"conforme {100 * good[v]['conforme'] / n:4.1f} %, pas de note {100 * good[v]['abstention'] / n:4.1f} %  (n = {n})")
print("\nVRAIES FAUTES AJOUTEES : part signalee (faute ou incertain)")
print("  " + " " * 15 + "".join(f"{f:>18s}" for f, _ in FAULTS))
for v in versions:
    print(f"  {v:13s}  " + "".join(f"{100 * a / max(b, 1):17.0f}%" for a, b in found[v].values()))

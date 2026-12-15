"""Coach v2 : note et conseils a partir de la 'zone normale' des signeurs.

Usage :
  python scripts/coach_v2.py 4718_1124952146            # une sequence du dataset (exclue des references)
  python scripts/coach_v2.py data/me/bye.parquet        # votre video (apres video_to_landmarks.py)
  python scripts/coach_v2.py --sign bye ...
"""
import argparse, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.manifold import ManifoldScorer, FingerManifoldScorer

ap = argparse.ArgumentParser()
ap.add_argument("items", nargs="+")
ap.add_argument("--sign", default="bye")
args = ap.parse_args()

npz = np.load(ROOT / f"data/processed/{args.sign}.npz")
data = {k: npz[k] for k in npz.keys()}
loc_file = ROOT / f"data/processed/{args.sign}_loc.npz"
use_loc = loc_file.exists()
if use_loc:                                   # emplacement du poignet disponible : on l'utilise
    from src.preprocessing import with_location
    loc = np.load(loc_file)
    data = {k: with_location(v, loc[k]) for k, v in data.items()}

for item in args.items:
    if item in data:
        seq, refs = data[item], {k: v for k, v in data.items() if k != item}
    else:
        from src.preprocessing import load_hand_and_location, with_location
        seq, l, _ = load_hand_and_location(item)
        if use_loc:
            seq = with_location(seq, l)
        refs = data
    s = FingerManifoldScorer().fit(refs)
    print(f"\n=== {pathlib.Path(item).stem} ({len(seq)} images) ===")
    ok, why = s.can_judge(seq)
    if not ok:
        print(f"Pas de note : {why}. Refaites la video (main bien visible, geste entier).")
        continue
    z = s.components_z(seq)
    print(f"Score : {s.score(seq):.0f}/100")
    print("Ecart a la zone normale (en sigma, 0 = typique, > 2 = inhabituel) :")
    for k, v in z.items():
        print(f"  {k:11s} {v:+.1f}")
    print("Conseils :")
    for t in s.explain(seq):
        print("  -", t)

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
from src.manifold import ManifoldScorer

ap = argparse.ArgumentParser()
ap.add_argument("items", nargs="+")
ap.add_argument("--sign", default="bye")
args = ap.parse_args()

npz = np.load(ROOT / f"data/processed/{args.sign}.npz")
data = {k: npz[k] for k in npz.keys()}

for item in args.items:
    if item in data:
        seq, refs = data[item], {k: v for k, v in data.items() if k != item}
    else:
        from src.preprocessing import preprocess
        seq, _ = preprocess(item)
        refs = data
    s = ManifoldScorer().fit(refs)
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

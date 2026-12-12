import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.compare import dtw
from src.feedback import analyse

data = np.load(ROOT / "data/processed/bye.npz")
expert_key = (ROOT / "data/processed/expert.txt").read_text().strip()
E = data[expert_key]

# calibration sur les distances reelles a l'expert
others = [k for k in data.keys() if k != expert_key]
dist = {k: dtw(data[k], E)[0] for k in others}
good, bad = np.percentile(list(dist.values()), [10, 100])
print(f"Calibration : 100/100 si distance <= {good:.3f}, 0/100 si >= {bad:.3f}")

keys = sys.argv[1:] or [max(dist, key=dist.get), min(dist, key=dist.get)]
for k in keys:
    r = analyse(data[k], E, good, bad)
    print(f"\n=== {k} vs expert {expert_key} ===")
    print(f"Score : {r['score']:.0f}/100 (distance {r['distance']:.3f})")
    if r["score"] >= 90:
        print("  Tres proche de l'expert, rien a corriger.")
    else:
        for t in r["conseils"]: print("  -", t)

from src.viz import compare_figure
(ROOT / "outputs").mkdir(exist_ok=True)
for k in keys:
    r = analyse(data[k], E, good, bad)
    out = ROOT / f"outputs/compare_{k}.png"
    compare_figure(data[k], E, f"{k} vs expert", out, r["score"])
    print("image :", out.relative_to(ROOT))

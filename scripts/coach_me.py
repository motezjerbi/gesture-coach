import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.preprocessing import preprocess
from src.compare import dtw
from src.feedback import analyse
from src.viz import compare_figure

data = np.load(ROOT / "data/processed/bye.npz")
expert_key = (ROOT / "data/processed/expert.txt").read_text().strip()
E = data[expert_key]
good, bad = np.percentile([dtw(data[k], E)[0] for k in data.keys() if k != expert_key], [10, 100])

for p in sys.argv[1:]:
    seq, hand = preprocess(p)
    r = analyse(seq, E, good, bad)
    name = pathlib.Path(p).stem
    print(f"\n=== {name} ({hand}, {len(seq)} frames) ===")
    print(f"Score : {r['score']:.0f}/100 (distance {r['distance']:.3f})")
    for t in r["conseils"]: print("  -", t)
    out = ROOT / f"outputs/me_{name}.png"
    compare_figure(seq, E, f"{name} vs expert", out, r["score"])
    print("image :", out.relative_to(ROOT))

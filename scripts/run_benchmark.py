"""Lance le banc de degradations controlees sur un signe.

Usage :
  python scripts/run_benchmark.py                 # signe bye (data/processed/bye.npz)
  python scripts/run_benchmark.py --sign hello
  python scripts/run_benchmark.py --synthetic     # sans donnees : gestes synthetiques

Sorties : outputs/benchmark_<signe>.csv (mesures brutes), .md (tableau), .png (courbes).
"""
import argparse, csv, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.compare import dtw
from src.scorers import SingleExpertDTW, KNearestDTW, canonical
from src.manifold import ManifoldScorer
from src import benchmark, degradations as dg

ap = argparse.ArgumentParser()
ap.add_argument("--sign", default="bye")
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--n-test", type=int, default=5, help="nombre de bons gestes a degrader")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--scorers", default="expert,knn,v2", help="liste parmi expert,knn,v2")
args = ap.parse_args()

if args.synthetic:
    from src.synthetic import population
    data, tag = population(30, rng=0), "synthetic"
else:
    npz = np.load(ROOT / f"data/processed/{args.sign}.npz")
    data, tag = {k: npz[k] for k in npz.keys()}, args.sign
data = {k: canonical(v) for k, v in data.items()}

# 1) les gestes de test = les n plus proches de la norme (medoides), retires des references
keys = list(data)
M = np.zeros((len(keys), len(keys)))
for i in range(len(keys)):
    for j in range(i + 1, len(keys)):
        M[i, j] = M[j, i] = dtw(data[keys[i]], data[keys[j]])[0]
order = np.argsort(M.sum(1))
tests = {keys[i]: data[keys[i]] for i in order[:args.n_test]}
refs = {k: v for k, v in data.items() if k not in tests}
print(f"{len(data)} gestes : {len(tests)} de test, {len(refs)} de reference")

# 2) scoreurs a comparer
make = {"expert": lambda: SingleExpertDTW(), "knn": lambda: KNearestDTW(k=args.k), "v2": lambda: ManifoldScorer()}
scorers = []
for name in args.scorers.split(","):
    t = time.time()
    scorers.append(make[name]().fit(refs))
    print(f"  construit {scorers[-1].name} en {time.time() - t:.0f} s")

# 3) degradations
rows = []
for s in scorers:
    t = time.time()
    rows += benchmark.run(s, tests)
    print(f"  {s.name} : {time.time() - t:.0f} s")
summary = benchmark.summarize(rows, {s.name: s.pop_std for s in scorers})
md = benchmark.to_markdown(summary)
print("\n" + md)

out = ROOT / "outputs"; out.mkdir(exist_ok=True)
with open(out / f"benchmark_{tag}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
(out / f"benchmark_{tag}.md").write_text(md + "\n")

# 4) courbes : badness moyenne (en ecarts-types) selon la severite
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    names = list(dg.CATALOG)
    fig, axes = plt.subplots(3, 5, figsize=(18, 10)); axes = axes.ravel()
    for ax, name in zip(axes, names):
        sevs, kind, unit = dg.CATALOG[name][2], dg.CATALOG[name][3], dg.CATALOG[name][4]
        xs = sorted(sevs)
        for s in scorers:
            ys = [np.mean([r["badness"] for r in rows if r["scoreur"] == s.name and r["degradation"] == name
                           and r["severite"] == v]) / s.pop_std for v in xs]
            ax.plot(xs, ys, "o-", label=s.name)
        ax.set_title(f"{name} ({kind})", color="tab:red" if kind == "faute" else "tab:green")
        ax.set_xlabel(unit); ax.grid(alpha=.3)
    axes[0].set_ylabel("badness (ecarts-types)"); axes[0].legend(fontsize=8)
    for ax in axes[len(names):]: ax.axis("off")
    fig.tight_layout(); fig.savefig(out / f"benchmark_{tag}.png", dpi=100)
    print("\ncourbes :", (out / f"benchmark_{tag}.png").relative_to(ROOT))
except ImportError:
    print("(matplotlib absent : pas de courbes)")
print("tableau :", (out / f"benchmark_{tag}.md").relative_to(ROOT))

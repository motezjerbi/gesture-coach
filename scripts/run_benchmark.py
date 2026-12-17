"""Lance le banc de degradations controlees sur un ou plusieurs signes.

Usage :
  python scripts/run_benchmark.py                 # signe bye (data/processed/bye.npz)
  python scripts/run_benchmark.py --signs bye,hello,thankyou --scorers expert,v2
  python scripts/run_benchmark.py --synthetic     # sans donnees : gestes synthetiques

Sorties dans outputs/ : benchmark_<signe>.csv (mesures brutes), .md (tableau), .png (courbes).
Avec plusieurs signes : en plus benchmark_moyenne.md (moyenne sur les signes, et nombre de
signes ou le verdict est OK).
"""
import argparse, csv, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.compare import dtw
from src.scorers import SingleExpertDTW, KNearestDTW, canonical
from src.manifold import ManifoldScorer, FingerManifoldScorer
from src import benchmark, degradations as dg

ap = argparse.ArgumentParser()
ap.add_argument("--signs", "--sign", default="bye", help="un ou plusieurs signes separes par des virgules")
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--n-test", type=int, default=10, help="nombre de bons gestes a degrader")
ap.add_argument("--max-refs", type=int, default=60, help="references tirees au hasard au-dela (vitesse)")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--emplacement", action="store_true",
                help="ajoute l'emplacement du poignet (<signe>_loc.npz) aux sequences")
ap.add_argument("--fautes-brutes", action="store_true",
                help="flexions toujours dans le sens deja plie (ancien banc) au lieu de 'loin de la norme'")
ap.add_argument("--scorers", default="expert,knn,v2", help="liste parmi expert,knn,v2,v3,enc,ens")
ap.add_argument("--encodeur", default=str(ROOT / "models/encodeur.pt"), help="modele pour le scoreur enc")
args = ap.parse_args()
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
MAKE = {"expert": lambda: SingleExpertDTW(), "knn": lambda: KNearestDTW(k=args.k),
        "v2": lambda: ManifoldScorer(), "v3": lambda: FingerManifoldScorer(), "v2brut": lambda: _named(ManifoldScorer(trim=False), "v2_sans_decoupe"), "enc": lambda: _enc(), "ens": lambda: _enc(ensemble=True)}


def _named(s, name):
    s.name = name
    return s


def _enc(ensemble=False):
    from src.encoder import EncoderScorer, EnsembleScorer, load as load_enc
    return (EnsembleScorer if ensemble else EncoderScorer)(load_enc(args.encodeur))


def load(sign):
    if sign == "synthetic":
        from src.synthetic import population
        data = population(30, rng=0)
    else:
        npz = np.load(ROOT / f"data/processed/{sign}.npz")
        data = {k: npz[k] for k in npz.keys()}
        if args.emplacement:
            from src.preprocessing import with_location
            loc = np.load(ROOT / f"data/processed/{sign}_loc.npz")
            data = {k: with_location(v, loc[k]) for k, v in data.items()}
    data = {k: canonical(v) for k, v in data.items()}
    if len(data) > args.max_refs + args.n_test:
        rng = np.random.default_rng(0)
        keep = rng.choice(list(data), args.max_refs + args.n_test, replace=False)
        data = {k: data[k] for k in keep}
    return data


def run_sign(sign):
    data = load(sign)
    # gestes de test = les n plus proches de la norme, retires des references
    keys = list(data)
    M = np.zeros((len(keys), len(keys)))
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            M[i, j] = M[j, i] = dtw(data[keys[i]], data[keys[j]])[0]
    order = np.argsort(M.sum(1))
    tests = {keys[i]: data[keys[i]] for i in order[:args.n_test]}
    refs = {k: v for k, v in data.items() if k not in tests}
    print(f"\n### {sign} : {len(data)} gestes, {len(tests)} de test, {len(refs)} de reference")
    scorers, rows = [], []
    for name in args.scorers.split(","):
        t = time.time()
        s = MAKE[name]().fit(refs)
        rows += benchmark.run(s, tests, refs=None if args.fautes_brutes else refs)
        scorers.append(s)
        print(f"  {s.name} : {time.time() - t:.0f} s")
    summary = benchmark.summarize(rows, {s.name: s.pop_std for s in scorers})
    md = benchmark.to_markdown(summary)
    print(md)
    with open(OUT / f"benchmark_{sign}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    (OUT / f"benchmark_{sign}.md").write_text(md + "\n")
    plot(sign, rows, scorers)
    return summary


def plot(sign, rows, scorers):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        return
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
    fig.suptitle(sign); fig.tight_layout(); fig.savefig(OUT / f"benchmark_{sign}.png", dpi=100)
    plt.close(fig)


signs = ["synthetic"] if args.synthetic else [s for s in args.signs.split(",") if s]
all_summaries = {}
for sign in signs:
    try:
        all_summaries[sign] = run_sign(sign)
    except FileNotFoundError:
        print(f"\n{sign} : data/processed/{sign}.npz introuvable (lancez scripts/build_signs.py)")

if len(all_summaries) > 1:
    md = benchmark.aggregate_markdown(all_summaries)
    print(f"\n### Moyenne sur {len(all_summaries)} signes\n" + md)
    suffix = "_emplacement" if args.emplacement else ""
    (OUT / f"benchmark_moyenne{suffix}.md").write_text(md + "\n")
    print(f"\ntableau moyen : outputs/benchmark_moyenne{suffix}.md")

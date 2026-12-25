"""Pre-entraine l'encodeur de gestes (phase 3), sans etiquettes, sur CPU.

Usage :
  python scripts/train_encoder.py --signs bird,duck,...            # signes de data/processed
  python scripts/train_encoder.py --all --exclude bye,bird,...      # tous sauf les signes du banc
Options : --emplacement (ajoute <signe>_loc.npz), --epochs, --dim, --out models/encodeur.pt

Bonne pratique : exclure les signes utilises par le banc d'essai, pour mesurer si
l'encodeur generalise a des signes qu'il n'a jamais vus.
"""
import argparse, json, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.scorers import canonical
from src.encoder import train_encoder, save

ap = argparse.ArgumentParser()
ap.add_argument("--signs", default="")
ap.add_argument("--all", action="store_true", help="tous les <signe>.npz de data/processed")
ap.add_argument("--exclude", default="")
ap.add_argument("--emplacement", action="store_true")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--dim", type=int, default=64)
ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--max-per-sign", type=int, default=400)
ap.add_argument("--out", default=str(ROOT / "models/encodeur.pt"))
args = ap.parse_args()

proc = ROOT / "data/processed"
if args.all:
    signs = sorted(p.stem for p in proc.glob("*.npz") if not p.stem.endswith(("_loc", "_face", "_other")))
else:
    signs = [s for s in args.signs.split(",") if s]
excl = set(s for s in args.exclude.split(",") if s)
signs = [s for s in signs if s not in excl]
if not signs:
    sys.exit("Aucun signe : precisez --signs ou --all")

seqs = []
for s in signs:
    d = np.load(proc / f"{s}.npz")
    keys = list(d)[: args.max_per_sign]
    if args.emplacement:
        from src.preprocessing import with_location
        loc = np.load(proc / f"{s}_loc.npz")
        seqs += [canonical(with_location(d[k], loc[k])) for k in keys]
    else:
        seqs += [canonical(d[k]) for k in keys]
print(f"{len(signs)} signes, {len(seqs)} sequences pour le pre-entrainement")
t = time.time()
model, hist = train_encoder(seqs, epochs=args.epochs, dim=args.dim, layers=args.layers)
out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
meta = {"signs": signs, "n_seqs": len(seqs), "emplacement": args.emplacement,
        "epochs": args.epochs, "history": hist}
save(model, out, meta)
out.with_suffix(".json").write_text(json.dumps({k: v for k, v in meta.items() if k != "history"}, indent=1))
print(f"modele sauve : {out} ({time.time() - t:.0f} s)")

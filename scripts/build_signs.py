"""Construit data/processed/<signe>.npz (main) et <signe>_loc.npz (emplacement du poignet
par rapport aux epaules) pour plusieurs signes, depuis train.csv.

Usage :
  python scripts/build_signs.py --list                     # signes disponibles et nombre de videos
  python scripts/build_signs.py --signs hello,thankyou     # quelques signes
  python scripts/build_signs.py --top 20                   # les 20 signes les plus fournis
Option --raw pour un autre dossier de donnees brutes (defaut : data/raw).
"""
import argparse, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from src.preprocessing import load_hand_and_location

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=str(ROOT / "data/raw"))
ap.add_argument("--list", action="store_true")
ap.add_argument("--signs", default="")
ap.add_argument("--top", type=int, default=0)
ap.add_argument("--max-per-sign", type=int, default=200)
ap.add_argument("--min-frames", type=int, default=5)
args = ap.parse_args()

raw = pathlib.Path(args.raw).expanduser()
df = pd.read_csv(raw / "train.csv")
# on retrouve les fichiers par leur NOM, ou qu'ils soient sous --raw (comme build_processed.py) :
# l'arborescence locale ne suit pas toujours la colonne path de train.csv
files = {p.name: p for p in raw.rglob("*.parquet")}
df["file"] = [files.get(pathlib.Path(p).name) for p in df.path]
avail = df[df.file.notna()]
counts = avail.sign.value_counts()
print(f"{len(df)} lignes dans train.csv, {len(files)} fichiers .parquet trouves sous {raw}, "
      f"{len(avail)} reconnus, {len(counts)} signes")

if args.list:
    for s, n in counts.items():
        print(f"  {s:20s} {n}")
    sys.exit()

signs = [s for s in args.signs.split(",") if s] or list(counts.index[:args.top])
if not signs:
    sys.exit("Precisez --signs, --top ou --list")
out_dir = ROOT / "data/processed"; out_dir.mkdir(parents=True, exist_ok=True)
for sign in signs:
    rows = avail[avail.sign == sign].head(args.max_per_sign)
    out, locs, skipped = {}, {}, 0
    for _, r in rows.iterrows():
        seq, loc, _ = load_hand_and_location(r.file)
        if len(seq) < args.min_frames:
            skipped += 1; continue
        key = f"{r.participant_id}_{r.sequence_id}"
        out[key], locs[key] = seq, loc
    np.savez(out_dir / f"{sign}.npz", **out)
    np.savez(out_dir / f"{sign}_loc.npz", **locs)     # emplacement du poignet / epaules
    lens = [len(v) for v in out.values()]
    print(f"{sign:15s} {len(out):4d} sequences (ignorees : {skipped}), "
          f"duree mediane {np.median(lens) if lens else 0:.0f} images, "
          f"{len(set(k.split('_')[0] for k in out))} personnes, "
          f"emplacement connu : {sum(not np.isnan(v).all() for v in locs.values())}/{len(locs)}")

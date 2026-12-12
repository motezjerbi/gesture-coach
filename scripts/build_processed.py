import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from src.preprocessing import preprocess

files = {p.name: p for p in (ROOT / "data/raw").rglob("*.parquet")}
print(len(files), "fichiers parquet trouves")
sel = pd.read_csv(ROOT / "data/raw/bye_selection.csv")
out = {}
for _, r in sel.iterrows():
    p = files.get(pathlib.Path(r.path).name)
    if p is None:
        print("manquant", r.path); continue
    seq, hand = preprocess(p)
    if len(seq) < 5:
        print("ignore", r.sequence_id, "(", len(seq), "frames )"); continue
    out[f"{r.participant_id}_{r.sequence_id}"] = seq
    print(r.participant_id, r.sequence_id, hand, seq.shape)
np.savez(ROOT / "data/processed/bye.npz", **out)
print(len(out), "sequences sauvees dans data/processed/bye.npz")

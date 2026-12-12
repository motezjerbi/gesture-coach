import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.compare import dtw

data = np.load(ROOT / "data/processed/bye.npz")
keys = list(data.keys())
n = len(keys)
M = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        M[i, j] = M[j, i] = dtw(data[keys[i]], data[keys[j]])[0]
np.save(ROOT / "data/processed/bye_dtw.npy", M)

score = M.sum(1) / (n - 1)
order = np.argsort(score)
print("EXPERT :", keys[order[0]], f"(distance moyenne {score[order[0]]:.3f})")
print("\nTop 5 les plus proches de la norme :")
for k in order[:5]: print(f"  {keys[k]:20s} {score[k]:.3f}")
print("\n5 les plus eloignes (profils 'debutant') :")
for k in order[-5:]: print(f"  {keys[k]:20s} {score[k]:.3f}")
(ROOT / "data/processed/expert.txt").write_text(keys[order[0]])

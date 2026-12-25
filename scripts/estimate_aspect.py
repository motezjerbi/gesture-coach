"""Estime le rapport largeur/hauteur 'effectif' des videos d'un jeu de gestes.

Idee : les os de la main ont une longueur fixe. Si x est ecrase (video en paysage, coordonnees
divisees par la largeur), les os horizontaux paraissent plus courts que les verticaux et leurs
longueurs relatives varient quand la main tourne. On cherche le facteur a (x multiplie par a)
qui rend les longueurs d'os les plus constantes : a ~ largeur/hauteur de la video d'origine.
Verifie sur une video connue 640x960 (0,667) : estime 0,65. Kaggle (20 signes) : mediane 0,75.

Usage : python scripts/estimate_aspect.py            (sur data/processed)
        python scripts/estimate_aspect.py ma_video.parquet
"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


def bone_variability(seq, a):
    s = seq[:, :21].astype(float).copy()
    s[..., 0] *= a
    L = np.stack([np.linalg.norm(s[:, i] - s[:, j], axis=-1) for i, j in BONES], 1)
    L = L / L.sum(1, keepdims=True)
    return float(np.mean(L.std(0) / L.mean(0)))


def estimate(seq, grid=np.linspace(0.3, 2.5, 89)):
    return float(grid[int(np.argmin([bone_variability(seq, a) for a in grid]))])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        from src.preprocessing import load_hand
        seq, _ = load_hand(sys.argv[1])
        print(f"rapport effectif : {estimate(seq):.2f}")
    else:
        est = []
        for p in sorted((ROOT / "data/processed").glob("*.npz")):
            if p.stem.endswith(("_loc", "_face", "_other")):
                continue
            d = np.load(p)
            est += [estimate(d[k]) for k in list(d)[:60] if len(d[k]) >= 8]
        print(f"{len(est)} gestes : mediane {np.median(est):.2f}, quartiles {np.percentile(est, [25, 75]).round(2)}")

"""Reconnaissance des videos de test copiees (asl_citizen.py --copier-test), par le MEME chemin
que l'application (lecture video a deux mains si le modele en a besoin, decoupage, points), et
par la mesure (points deja extraits du meme signeur dans data/asl_citizen_2mains ou data/asl_citizen).
Si les deux donnent la meme chose, l'application traite les videos comme la mesure.

Usage :
  python scripts/essai_videos_citizen.py                       # dossier par defaut
  python scripts/essai_videos_citizen.py --dossier /mnt/c/Users/user/Videos/gesture_coach_test
"""
import argparse, pathlib, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from src import app_logic as al

ap = argparse.ArgumentParser()
ap.add_argument("--dossier", default="/mnt/c/Users/user/Videos/gesture_coach_test")
args = ap.parse_args()

rec = al.load_recognizer()
if rec is None:
    sys.exit("lancez d'abord scripts/train_recognizer.py")
fmt = al.recognition_format(rec)
from asl_citizen import OUT, OUT2
root = OUT2 if fmt == "deux_mains" else OUT
print(f"modele : {len(rec.signs)} signes, {rec.n_points} points ({'deux mains' if fmt == 'deux_mains' else 'une main'}), "
      f"seuil de confiance {rec.threshold:.2f}")
from src.video import video_to_dataframe
fmt_top = lambda r: ", ".join(f"{s} {100 * p:.0f} %" for s, p in r["top"])
ok_app = n = 0
for f in sorted(pathlib.Path(args.dossier).expanduser().glob(f"{al.TEST_PREFIX}*")):
    parts = f.stem.split("__")
    sign, who = parts[1], parts[2]
    vid = parts[3] if len(parts) > 3 else "*"       # anciennes copies : sans nom de video
    df, nf, wh = video_to_dataframe(f, num_hands=2 if fmt == "deux_mains" else 1)
    pq = pathlib.Path(tempfile.mkdtemp()) / "v.parquet"; df.to_parquet(pq)
    kept, _ = al.keep_main_segment(pq, 10)
    line = f"{sign:12s} ({who}) | application : "
    if kept is None:
        line += "video refusee (main absente au milieu)"
    else:
        seq, _ = al.seq_from_parquet(kept, use_loc=fmt)
        r = al.recognize(rec, seq)
        line += "epaules absentes" if r is None else fmt_top(r) + ("" if r["sur"] else "  [peu sur]")
        if r is not None:
            n += 1; ok_app += r["top"][0][0] == sign
    stored = sorted((root / sign).glob(f"test__{who}__{vid}.npy")) if (root / sign).exists() else []
    if len(stored) > 1:
        line += f" | mesure : {len(stored)} videos de ce signeur, laquelle ? (recopiez avec --copier-test)"
    elif stored:
        line += " | mesure : " + fmt_top(al.recognize(rec, np.load(stored[0])))
    print(line)
print(f"\napplication : {ok_app}/{n} bons signes")

"""Pourquoi une video est-elle mal reconnue ? Compare la video aux natifs d'un signe.

Usage :
  python scripts/diagnose_recognition.py ma_video.mp4 --signe drink
  (ou un .parquet deja extrait)
Affiche :
  1. la reconnaissance telle quelle ;
  2. la reconnaissance si l'on remplace une famille de caracteristiques (main, emplacement,
     visage) par celle d'un natif typique du signe : si le bon signe revient, c'est cette
     famille qui pose probleme ;
  3. les caracteristiques de la video les plus eloignees des natifs (en ecarts types robustes).
"""
import argparse, pathlib, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src import app_logic as al
from src.features import hand_features, FEATURE_NAMES
from src.recognizer import trim

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--signe", required=True, help="le signe que vous avez vraiment fait")
ap.add_argument("--reference", default="kaggle", choices=["kaggle", "citizen"],
                help="a qui comparer : clips Kaggle ou videos webcam ASL Citizen (data/asl_citizen)")
args = ap.parse_args()

path = pathlib.Path(args.video).expanduser()
rec = al.load_recognizer()
if rec is None:
    sys.exit("lancez d'abord scripts/train_recognizer.py")
fmt = al.recognition_format(rec)
if path.suffix.lower() != ".parquet":
    from src.video import video_to_dataframe
    df, n, w = video_to_dataframe(path, num_hands=2 if fmt == "deux_mains" else 1)
    print(f"{n} images lues, main detectee sur {w}")
    path = pathlib.Path(tempfile.mkdtemp()) / "video.parquet"; df.to_parquet(path)
kept, info = al.keep_main_segment(path, 10)
if kept is None:
    sys.exit(f"main absente au milieu de la video : {info}")
seq, has_loc = al.seq_from_parquet(kept, use_loc=fmt)
seq = seq[:, :rec.n_points]
print(f"modele : {len(rec.signs)} signes, {rec.n_points} points, mouvement {'oui' if rec.motion else 'non'}")

def show(title, s):
    top = sorted(rec.proba(s).items(), key=lambda kv: -kv[1])
    rank = [k for k, _ in top].index(args.signe) + 1 if args.signe in rec.signs else None
    print(f"{title:38s} " + ", ".join(f"{k} {100 * p:.0f} %" for k, p in top[:3])
          + (f"   | {args.signe} : rang {rank}, {100 * dict(top)[args.signe]:.0f} %" if rank else ""))

if args.reference == "citizen":
    sys.path.insert(0, str(ROOT / "scripts"))
    from asl_citizen import load as load_citizen, OUT, OUT2
    natives = [v for v in load_citizen(root=OUT2 if fmt == "deux_mains" else OUT).get(args.signe, []) if len(v) >= 8]
    if not natives:
        sys.exit(f"pas de video ASL Citizen pour {args.signe}")
    print(f"reference : {len(natives)} videos webcam ASL Citizen")
else:
    natives = [v for v in al.load_sign_for_recognition(args.signe, two_hands=fmt == "deux_mains").values() if len(v) >= 8]
natives = [v[:, :rec.n_points] for v in natives]
# natif typique : celui dont les caracteristiques moyennes sont les plus proches de la mediane
F = np.array([hand_features(trim(v)).mean(0) for v in natives])
med = np.median(F, 0); iqr = np.subtract(*np.percentile(F, [75, 25], 0)) / 1.35 + 1e-3
typ = natives[int(np.argmin((((F - med) / iqr) ** 2).sum(1)))]

print("\n1. Reconnaissance")
show("video telle quelle", seq)
print("\n2. En remplacant une famille par celle d'un natif typique")
t = np.linspace(0, len(typ) - 1, len(seq)).round().astype(int)
fams = {"forme de la main": slice(0, 21), "emplacement (epaules)": slice(21, 22),
        "pouce/index par rapport a la bouche": slice(22, 24)}
for name, sl in fams.items():
    if sl.start >= seq.shape[1]:
        continue
    s = seq.copy(); s[:, sl] = typ[t, sl]
    show(f"sans votre {name}", s)

print("\n3. Caracteristiques les plus eloignees des natifs (moyenne sur le geste)")
names = FEATURE_NAMES[:24] + ["pouce / bouche horizontal", "pouce / bouche vertical",
                              "index / bouche horizontal", "index / bouche vertical"]
f = hand_features(trim(seq)).mean(0)
z = (f - med) / iqr
for j in np.argsort(-np.abs(z))[:8]:
    print(f"  {names[j]:32s} video {f[j]:7.2f}   natifs {med[j]:7.2f} (+/- {iqr[j]:.2f})   ecart {z[j]:+.1f}")

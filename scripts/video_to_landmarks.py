"""Video -> parquet au format Kaggle (frame, type, landmark_index, x, y, z), main + epaules.

Usage : python scripts/video_to_landmarks.py ma_video.mp4   ->  ma_video.parquet
(Plus simple : l'interface `streamlit run app.py` fait cette etape toute seule.)
"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.video import video_to_dataframe

video = pathlib.Path(sys.argv[1])
df, n, with_hand = video_to_dataframe(video)
out = video.with_suffix(".parquet")
df.to_parquet(out)
print(f"{n} images lues, main detectee sur {with_hand} -> {out}")

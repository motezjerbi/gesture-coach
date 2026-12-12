"""Video -> parquet au format Kaggle (frame, type, landmark_index, x, y, z)."""
import sys, pathlib, urllib.request
import cv2, mediapipe as mp, pandas as pd
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/hand_landmarker.task"
URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
if not MODEL.exists():
    urllib.request.urlretrieve(URL, MODEL)

video = pathlib.Path(sys.argv[1])
opts = vision.HandLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(MODEL)),
                                    running_mode=vision.RunningMode.VIDEO, num_hands=1)
lm = vision.HandLandmarker.create_from_options(opts)
cap = cv2.VideoCapture(str(video))
fps = cap.get(cv2.CAP_PROP_FPS) or 30
rows, f = [], 0
while True:
    ok, img = cap.read()
    if not ok: break
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(f * 1000 / fps))
    if res.hand_landmarks:
        hand = "left_hand" if res.handedness[0][0].category_name == "Left" else "right_hand"
        for i, p in enumerate(res.hand_landmarks[0]):
            rows.append(dict(frame=f, type=hand, landmark_index=i, x=p.x, y=p.y, z=p.z))
    f += 1
out = video.with_suffix(".parquet")
pd.DataFrame(rows).to_parquet(out)
print(f"{f} frames lues, main detectee sur {len(rows)//21} -> {out}")

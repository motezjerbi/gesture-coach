"""Video -> points MediaPipe (main + epaules) au format Kaggle (frame, type, landmark_index, x, y, z).

On detecte la main (21 points) ET la pose du corps (pour les epaules, points 11 et 12) :
l'emplacement de la main par rapport au corps fait partie du jugement du coach.
Les modeles MediaPipe (~13 Mo) sont telecharges une seule fois dans models/.
"""
import pathlib, urllib.request

# Les coordonnees MediaPipe sont divisees par la largeur (x) et la hauteur (y) de l'image : sur une
# video en paysage, la main est donc 'ecrasee' en largeur par rapport a une video en portrait.
# Les videos Kaggle (references des natifs) ont un rapport largeur/hauteur d'environ 0,75 (mesure :
# longueurs des os les plus constantes, mediane sur 1 043 gestes, scripts/estimate_aspect.py).
# On ramene donc chaque video perso a cette convention : x et z multiplies par (L/H) / 0,75.
KAGGLE_ASPECT = 0.75

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = {
    "hand": (ROOT / "models/hand_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"),
    "pose": (ROOT / "models/pose_landmarker_lite.task",
             "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"),
}


def _model(name):
    path, url = MODELS[name]
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return str(path)


def video_to_dataframe(video, progress=None):
    """Lit la video image par image (format portrait/paysage compense, voir KAGGLE_ASPECT).
    progress(fraction) est appele pendant la lecture.
    Retourne (DataFrame au format Kaggle, nombre d'images lues, images avec une main)."""
    import cv2, mediapipe as mp, pandas as pd
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    hand_lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=_model("hand")),
        running_mode=vision.RunningMode.VIDEO, num_hands=1))
    pose_lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=_model("pose")),
        running_mode=vision.RunningMode.VIDEO))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fx = None
    rows, f, with_hand = [], 0, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if fx is None:          # taille reelle de l'image decodee (rotation du telephone appliquee)
            fx = (img.shape[1] / img.shape[0]) / KAGGLE_ASPECT
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        t_ms = int(f * 1000 / fps)
        res = hand_lm.detect_for_video(image, t_ms)
        if res.hand_landmarks:
            with_hand += 1
            hand = "left_hand" if res.handedness[0][0].category_name == "Left" else "right_hand"
            rows += [dict(frame=f, type=hand, landmark_index=i, x=p.x * fx, y=p.y, z=p.z * fx)
                     for i, p in enumerate(res.hand_landmarks[0])]
            pose = pose_lm.detect_for_video(image, t_ms)
            if pose.pose_landmarks:
                rows += [dict(frame=f, type="pose", landmark_index=i, x=p.x * fx, y=p.y, z=p.z)
                         for i, p in enumerate(pose.pose_landmarks[0])]
        f += 1
        if progress and f % 5 == 0:
            progress(min(f / total, 1.0))
    cap.release()
    hand_lm.close(); pose_lm.close()
    cols = ["frame", "type", "landmark_index", "x", "y", "z"]
    return merge_single_hand_labels(pd.DataFrame(rows, columns=cols)), f, with_hand


def merge_single_hand_labels(df):
    """Une seule main suivie (num_hands=1), mais MediaPipe change parfois l'etiquette gauche/droite
    d'une image a l'autre (main tournee, devant le visage). Sans correction, les images de l'autre
    etiquette etaient jetees : sur la video 'drink' de Lolo, 38 images au moment ou la main est a la
    bouche. Si aucune image ne contient deux mains, toutes recoivent l'etiquette majoritaire."""
    hands = df.type.isin(["left_hand", "right_hand"])
    if not hands.any() or df[hands].groupby("frame").type.nunique().max() > 1:
        return df
    df = df.copy()
    df.loc[hands, "type"] = df[hands].type.value_counts().idxmax()
    return df

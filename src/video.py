"""Video -> points MediaPipe (main + epaules) au format Kaggle (frame, type, landmark_index, x, y, z).

On detecte la main (21 points) ET la pose du corps (pour les epaules, points 11 et 12) :
l'emplacement de la main par rapport au corps fait partie du jugement du coach.
Les modeles MediaPipe (~13 Mo) sont telecharges une seule fois dans models/.
"""
import numpy as np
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


def _track_two_hands(dets, dup=0.04):
    """num_hands=2 : MediaPipe se trompe souvent d'etiquette gauche/droite, et voit parfois la
    meme main deux fois. dets : par image, liste de (poignet (x, y), etiquette MediaPipe).
    On suit deux pistes (A, B) : chaque detection va a la piste dont le poignet etait le plus
    proche juste avant ; une detection a moins de `dup` d'une autre est un doublon (ignoree).
    Chaque piste prend l'etiquette que MediaPipe lui donne le plus souvent (la plus fournie
    choisit d'abord). Retourne, par image, {indice de la detection: 'left_hand' / 'right_hand'}."""
    last, assign, votes = {}, [], {"A": [], "B": []}
    for frame in dets:
        keep = []
        for i, (w, lab) in enumerate(frame):
            if all(np.linalg.norm(np.subtract(w, frame[j][0])) >= dup for j in keep):
                keep.append(i)
        keep = keep[:2]
        got = {}
        if len(keep) == 2:
            i, j = keep
            if last:
                d = lambda k, t: np.linalg.norm(np.subtract(frame[k][0], last[t])) if t in last else 0.5
                got = {i: "A", j: "B"} if d(i, "A") + d(j, "B") <= d(i, "B") + d(j, "A") else {i: "B", j: "A"}
            else:
                i, j = sorted(keep, key=lambda k: frame[k][0][0])
                got = {i: "A", j: "B"}
        elif keep:
            i = keep[0]
            dist = {t: np.linalg.norm(np.subtract(frame[i][0], last[t])) for t in last}
            t = min(dist, key=dist.get) if dist else "A"
            if len(last) == 1 and dist[t] > 0.3:           # loin de la seule main connue : c'est l'autre
                t = "B" if t == "A" else "A"
            got = {i: t}
        for i, t in got.items():
            last[t] = frame[i][0]; votes[t].append(frame[i][1])
        assign.append(got)
    order = sorted(votes, key=lambda t: -len(votes[t]))
    names = {}
    for t in order:
        v = votes[t]
        pref = max(("left_hand", "right_hand"), key=v.count) if v else "right_hand"
        names[t] = pref if pref not in names.values() else ({"left_hand": "right_hand", "right_hand": "left_hand"}[pref])
    return [{i: names[t] for i, t in got.items()} for got in assign]


def video_to_dataframe(video, progress=None, num_hands=1):
    """Lit la video image par image (format portrait/paysage compense, voir KAGGLE_ASPECT).
    progress(fraction) est appele pendant la lecture.
    num_hands=2 : suit aussi l'autre main (signes a deux mains), etiquettes stabilisees.
    Retourne (DataFrame au format Kaggle, nombre d'images lues, images avec une main)."""
    import cv2, mediapipe as mp, pandas as pd
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    hand_lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=_model("hand")),
        running_mode=vision.RunningMode.VIDEO, num_hands=num_hands))
    pose_lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=_model("pose")),
        running_mode=vision.RunningMode.VIDEO))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fx = None
    rows, f, with_hand = [], 0, 0
    frames2 = []                    # num_hands=2 : (image, mains) gardes pour etiqueter a la fin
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
            if num_hands == 1:
                hand = "left_hand" if res.handedness[0][0].category_name == "Left" else "right_hand"
                rows += [dict(frame=f, type=hand, landmark_index=i, x=p.x * fx, y=p.y, z=p.z * fx)
                         for i, p in enumerate(res.hand_landmarks[0])]
            else:
                frames2.append((f, [([(p.x * fx, p.y, p.z * fx) for p in lm],
                                     "left_hand" if hd[0].category_name == "Left" else "right_hand")
                                    for lm, hd in zip(res.hand_landmarks, res.handedness)]))
            pose = pose_lm.detect_for_video(image, t_ms)
            if pose.pose_landmarks:
                rows += [dict(frame=f, type="pose", landmark_index=i, x=p.x * fx, y=p.y, z=p.z)
                         for i, p in enumerate(pose.pose_landmarks[0])]
        f += 1
        if progress and f % 5 == 0:
            progress(min(f / total, 1.0))
    cap.release()
    hand_lm.close(); pose_lm.close()
    if frames2:
        labels = _track_two_hands([[(pts[0][:2], lab) for pts, lab in hs] for _, hs in frames2])
        for (fr, hs), lab in zip(frames2, labels):
            for k, name in lab.items():
                rows += [dict(frame=fr, type=name, landmark_index=i, x=x, y=y, z=z)
                         for i, (x, y, z) in enumerate(hs[k][0])]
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

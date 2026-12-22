"""Charge une sequence MediaPipe (Parquet) et la normalise en (T, 21, 3)."""
import numpy as np
import pandas as pd

HANDS = ["left_hand", "right_hand"]
WRIST, MIDDLE_MCP = 0, 9


def load_hand(path):
    """Retourne (sequence T x 21 x 3, nom de la main dominante)."""
    df = pd.read_parquet(path)
    hand = max(HANDS, key=lambda h: df[df.type == h].x.notna().sum())
    sub = df[df.type == hand].sort_values(["frame", "landmark_index"])
    arr = sub[["x", "y", "z"]].to_numpy(dtype=np.float32).reshape(-1, 21, 3)
    arr = arr[~np.isnan(arr).any(axis=(1, 2))]   # retire les frames vides
    return arr, hand


def normalize(seq, hand):
    """Poignet a l'origine, taille de main = 1, mains gauches en miroir."""
    seq = seq - seq[:, WRIST:WRIST + 1, :]
    size = np.linalg.norm(seq[:, MIDDLE_MCP, :2], axis=1).mean()
    seq = seq / (size + 1e-8)
    if hand == "left_hand":
        seq[..., 0] *= -1
    return seq


def preprocess(path):
    seq, hand = load_hand(path)
    return normalize(seq, hand), hand


# ---------- emplacement et trajet de la main (parametres "emplacement" et "mouvement") ----------
L_SHOULDER, R_SHOULDER = 11, 12          # indices MediaPipe Pose
MOUTH_L, MOUTH_R = 9, 10
THUMB_TIP, INDEX_TIP = 4, 8


def _pose_track(df, idx, frames):
    """Position (x, y) d'un point de pose pour chaque frame demandee (trous interpoles)."""
    p = df[(df.type == "pose") & (df.landmark_index == idx)].set_index("frame")[["x", "y"]]
    p = p.reindex(frames).interpolate(limit_direction="both")
    return p.to_numpy(dtype=np.float32)


OTHER_REST = (0.0, 1.5)   # main non detectee : en general au repos, sous le cadre (1,5 largeur d'epaules sous les epaules)


def load_hand_and_location(path, face=False, other=False):
    """Retourne (main T x 21 x 3 normalisee, emplacement T x 2, nom de la main).

    Emplacement = position du poignet par rapport au milieu des epaules, divisee par la
    largeur des epaules, dans le repere des epaules (x le long de la ligne des epaules,
    y perpendiculaire, vers le bas ; x en miroir pour les mains gauches). C'est ce que le pretraitement de la main jette en mettant le poignet a
    l'origine : OU se fait le geste et QUEL trajet il suit.
    Si la pose est absente, l'emplacement vaut NaN (le scoreur l'ignorera).
    face=True : retourne en plus (T, 4) = bouts du pouce puis de l'index par rapport au milieu
    de la bouche, meme repere et meme unite (largeur des epaules). Sert a la reconnaissance :
    beaucoup de signes ne different que par l'endroit touche pres du visage.
    other=True (avec face=True) : retourne aussi (T, 4) = poignet puis bout de l'index de
    l'AUTRE main, meme repere ; main absente -> position de repos OTHER_REST.
    """
    df = pd.read_parquet(path)
    hand = max(HANDS, key=lambda h: df[df.type == h].x.notna().sum())
    sub = df[df.type == hand].sort_values(["frame", "landmark_index"])
    frames = sub.frame.unique()
    arr = sub[["x", "y", "z"]].to_numpy(dtype=np.float32).reshape(-1, 21, 3)
    keep = ~np.isnan(arr).any(axis=(1, 2))
    arr, frames = arr[keep], frames[keep]
    if (df.type == "pose").any():
        ls, rs = _pose_track(df, L_SHOULDER, frames), _pose_track(df, R_SHOULDER, frames)
        center = (ls + rs) / 2
        width = np.nanmedian(np.linalg.norm(ls - rs, axis=1))
        loc = (arr[:, WRIST, :2] - center) / (width + 1e-8)
        # repere des epaules : l'axe x suit la ligne des epaules (insensible a une camera penchee)
        d = ls - rs
        ang = np.arctan2(np.nanmedian(d[:, 1]), np.nanmedian(d[:, 0]))
        c, s = np.cos(-ang), np.sin(-ang)
        R = np.array([[c, -s], [s, c]]).T
        loc = loc @ R
        mouth = (_pose_track(df, MOUTH_L, frames) + _pose_track(df, MOUTH_R, frames)) / 2
        fc = np.concatenate([(arr[:, k, :2] - mouth) / (width + 1e-8) @ R for k in (THUMB_TIP, INDEX_TIP)], 1)
        oth = np.tile(np.array(OTHER_REST * 2, dtype=np.float32), (len(arr), 1))
        o = [h for h in HANDS if h != hand][0]
        for j, k in enumerate((WRIST, INDEX_TIP)):
            q = df[(df.type == o) & (df.landmark_index == k)].set_index("frame")[["x", "y"]]
            q = q[~q.index.duplicated()].reindex(frames).to_numpy(dtype=np.float32)
            ok = ~np.isnan(q).any(1)
            oth[ok, 2 * j:2 * j + 2] = ((q[ok] - center[ok]) / (width + 1e-8)) @ R
    else:
        loc = np.full((len(arr), 2), np.nan, dtype=np.float32)
        fc = np.full((len(arr), 4), np.nan, dtype=np.float32)
        oth = np.full((len(arr), 4), np.nan, dtype=np.float32)
    if hand == "left_hand":
        loc[:, 0] *= -1
        fc[:, [0, 2]] *= -1
        oth[:, [0, 2]] *= -1
    if face and other:
        return normalize(arr, hand), loc.astype(np.float32), fc.astype(np.float32), oth.astype(np.float32), hand
    if face:
        return normalize(arr, hand), loc.astype(np.float32), fc.astype(np.float32), hand
    return normalize(arr, hand), loc.astype(np.float32), hand


def with_location(hand, loc):
    """Assemble main (T, 21, 3) + emplacement (T, 2) en une sequence (T, 22, 3).
    Avec loc (T, 2k) : k points en plus (T, 21 + k, 3), par ex. poignet + pouce + index / bouche."""
    k = loc.shape[1] // 2
    extra = np.zeros((len(hand), k, 3), dtype=np.float32)
    extra[:, :, :2] = np.nan_to_num(loc).reshape(len(hand), k, 2)
    return np.concatenate([hand.astype(np.float32), extra], 1)

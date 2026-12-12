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

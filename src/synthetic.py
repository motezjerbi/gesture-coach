"""Gestes synthetiques : une main qui fait 'au revoir' (doigts qui se plient).

Sert a tester le code et le banc d'essai SANS les donnees Kaggle.
Ce n'est pas un substitut aux vraies donnees : seulement un banc de controle.
"""
import numpy as np
from src.degradations import FINGER_CHAINS, finger_flexion, rotation_matrix

# main droite ouverte, paume face camera, poignet a l'origine, y vers le bas (comme MediaPipe)
_BASE = {"pouce": (-0.45, -0.15, [0.3, 0.3, 0.25, 0.22], -0.9),
         "index": (-0.25, -0.95, [0.0, 0.42, 0.25, 0.2], -0.12),
         "majeur": (0.0, -1.0, [0.0, 0.45, 0.28, 0.22], 0.0),
         "annulaire": (0.22, -0.93, [0.0, 0.42, 0.26, 0.2], 0.12),
         "auriculaire": (0.4, -0.8, [0.0, 0.33, 0.2, 0.18], 0.25)}


def open_hand(rng=None, jitter_bones=0.0):
    """Pose (21, 3) d'une main ouverte, longueurs d'os legerement variables."""
    rng = np.random.default_rng(rng)
    pts = np.zeros((21, 3))
    for f, (x, y, lengths, spread) in _BASE.items():
        chain = FINGER_CHAINS[f]
        base = np.array([x, y, 0.0]) * (1 + jitter_bones * rng.normal())
        if f == "pouce":
            base = np.array([-0.25, -0.12, 0.0])
        pts[chain[0]] = base
        d = np.array([np.sin(spread), -np.cos(spread), 0.0])
        if f == "pouce":
            d = np.array([-0.8, -0.6, 0.0])
        for k in range(1, 4):
            L = lengths[k] * (1 + jitter_bones * rng.normal())
            pts[chain[k]] = pts[chain[k - 1]] + L * d
    pts[:, 2] = 0.02 * rng.normal(size=21) * (jitter_bones > 0)
    return pts


def wave(T=40, n_waves=2, max_flex=70.0, rng=None, person=0.0):
    """Sequence (T, 21, 3) : les 4 doigts se plient et se deplient n_waves fois.

    person (0..1) : ecart au geste 'ideal' (amplitude et rythme moins reguliers).
    """
    rng = np.random.default_rng(rng)
    hand = open_hand(rng, jitter_bones=0.03)
    t = np.linspace(0, 1, T)
    flex = max_flex * (1 - person * rng.uniform(0.3, 0.8)) * 0.5 * (1 - np.cos(2 * np.pi * n_waves * t))
    seq = np.repeat(hand[None], T, 0)
    for f in ["index", "majeur", "annulaire", "auriculaire"]:
        lag = person * rng.uniform(-0.1, 0.1)
        fl = np.interp(t, t + lag, flex)
        seq = np.stack([finger_flexion(seq[i:i + 1], 10 + fl[i], finger=f, sign=1.0)[0] for i in range(T)])
    R = rotation_matrix(rng.normal(size=3), rng.normal(0, 5 + 15 * person))
    seq = seq @ R.T
    return (seq + rng.normal(0, 0.005, seq.shape)).astype(np.float32)


def population(n=30, rng=0, spread=0.3):
    """n personnes : la plupart proches du geste ideal, quelques 'debutants'."""
    rng = np.random.default_rng(rng)
    out = {}
    for k in range(n):
        person = min(1.0, abs(rng.normal(0, spread)))
        T = int(rng.integers(25, 60))
        out[f"synth_{k:02d}"] = wave(T=T, rng=rng, person=person)
    return out

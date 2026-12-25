"""Format de la video (portrait / paysage) : la main ne doit pas etre deformee."""
import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from estimate_aspect import estimate
from src.synthetic import wave


def test_estimation_du_format_retrouve_un_ecrasement_connu():
    s = wave(T=40, rng=1)
    assert abs(estimate(s) - 1.0) <= 0.1               # main non deformee
    t = s.copy(); t[..., 0] *= 0.5                     # x ecrase de moitie (video en paysage)
    assert abs(estimate(t) - 2.0) <= 0.2               # il faut multiplier x par ~2


def test_etiquette_gauche_droite_instable_fusionnee():
    import pandas as pd
    from src.video import merge_single_hand_labels
    rows = [dict(frame=f, type="left_hand" if f < 7 else "right_hand", landmark_index=i, x=0.5, y=0.5, z=0.0)
            for f in range(10) for i in range(21)]
    out = merge_single_hand_labels(pd.DataFrame(rows))
    assert set(out.type) == {"left_hand"} and len(out) == 210
    rows += [dict(frame=0, type="right_hand", landmark_index=i, x=0.2, y=0.5, z=0.0) for i in range(21)]
    two = pd.DataFrame(rows)                       # deux mains sur une image : on ne touche a rien
    assert merge_single_hand_labels(two).type.equals(two.type)

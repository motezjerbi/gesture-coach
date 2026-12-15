import numpy as np
import pandas as pd
from src.preprocessing import load_hand_and_location, preprocess


def _fake_parquet(path, hand="right_hand", T=6, with_pose=True):
    rows = []
    for t in range(T):
        for i in range(21):
            x = np.nan if t == 2 else 0.5 + 0.01 * i + 0.02 * t     # frame 2 : main non detectee
            rows.append((t, hand, i, x, 0.4 + 0.01 * i, 0.0))
        if with_pose:
            for i in range(33):
                x = {11: 0.6, 12: 0.4}.get(i, 0.5)
                rows.append((t, "pose", i, x, 0.7, 0.0))
    pd.DataFrame(rows, columns=["frame", "type", "landmark_index", "x", "y", "z"]).to_parquet(path)


def test_emplacement_par_rapport_aux_epaules(tmp_path):
    p = tmp_path / "a.parquet"; _fake_parquet(p)
    hand, loc, name = load_hand_and_location(p)
    ref, _ = preprocess(p)
    assert np.allclose(hand, ref) and loc.shape == (5, 2) and name == "right_hand"
    # poignet x = 0.5 + 0.02 t, centre des epaules 0.5, largeur 0.2
    assert np.allclose(loc[:, 0], [0, 0.1, 0.3, 0.4, 0.5], atol=1e-5)
    assert np.allclose(loc[:, 1], (0.4 - 0.7) / 0.2, atol=1e-5)


def test_main_gauche_en_miroir_et_pose_absente(tmp_path):
    p = tmp_path / "b.parquet"; _fake_parquet(p, hand="left_hand")
    _, loc, _ = load_hand_and_location(p)
    assert np.allclose(loc[:, 0], [0, -0.1, -0.3, -0.4, -0.5], atol=1e-5)
    q = tmp_path / "c.parquet"; _fake_parquet(q, with_pose=False)
    assert np.isnan(load_hand_and_location(q)[1]).all()

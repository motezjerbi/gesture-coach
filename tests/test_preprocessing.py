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


def test_pouce_et_index_par_rapport_a_la_bouche(tmp_path):
    p = tmp_path / "f.parquet"; _fake_parquet(p)
    _, loc, fc, _ = load_hand_and_location(p, face=True)
    t = np.array([0, 1, 3, 4, 5])                        # image 2 sans main
    # bouche (points 9 et 10) en (0.5, 0.7) ; bout du pouce (4) x = 0.54 + 0.02 t, y = 0.44
    assert fc.shape == (5, 4)
    assert np.allclose(fc[:, 0], (0.04 + 0.02 * t) / 0.2, atol=1e-5)
    assert np.allclose(fc[:, 1], (0.44 - 0.7) / 0.2, atol=1e-5)
    assert np.allclose(fc[:, 2], (0.08 + 0.02 * t) / 0.2, atol=1e-5)   # index (8)
    from src.preprocessing import with_location
    hand = np.zeros((5, 21, 3), np.float32)
    assert with_location(hand, np.concatenate([loc, fc], 1)).shape == (5, 24, 3)


def test_autre_main(tmp_path):
    p = tmp_path / "o.parquet"; _fake_parquet(p)
    *_, oth, _ = load_hand_and_location(p, face=True, other=True)
    assert np.allclose(oth, [0.0, 1.5, 0.0, 1.5])                 # autre main absente : au repos
    rows = pd.read_parquet(p)
    extra = [(t, "left_hand", i, 0.3, 0.8, 0.0) for t in (0, 1, 3) for i in range(21)]
    pd.concat([rows, pd.DataFrame(extra, columns=rows.columns)]).to_parquet(p)
    *_, oth, _ = load_hand_and_location(p, face=True, other=True)
    # poignet de l'autre main en (0.3, 0.8) ; epaules centrees en (0.5, 0.7), largeur 0.2
    assert np.allclose(oth[:3, :2], [(0.3 - 0.5) / 0.2, (0.8 - 0.7) / 0.2], atol=1e-5)   # images 0, 1, 3
    assert np.allclose(oth[3:, :2], [0.0, 1.5])                                          # images 4, 5 : absente


def test_suivi_deux_mains():
    from src.video import _track_two_hands
    R, L = "right_hand", "left_hand"
    dets = [[((0.5, 0.5), R)],                              # main principale seule
            [((0.52, 0.5), L), ((0.1, 0.7), R)],            # etiquettes de MediaPipe inversees
            [((0.53, 0.5), R), ((0.535, 0.5), R)],          # meme main vue deux fois
            [((0.12, 0.7), L)],                             # seulement l'autre main
            [((0.55, 0.5), R), ((0.1, 0.7), L)]]
    lab = _track_two_hands(dets)
    main = [lab[0][0], lab[1][0], lab[2][0], lab[4][0]]
    assert len(set(main)) == 1 and main[0] == R             # toujours la meme etiquette, celle majoritaire
    assert lab[1][1] == lab[3][0] == lab[4][1] == L
    assert len(lab[2]) == 1                                 # doublon ignore

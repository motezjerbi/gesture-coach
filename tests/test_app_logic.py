"""Logique de l'interface : sans Streamlit ni donnees reelles (signes synthetiques)."""
import numpy as np
from src import app_logic as al
from src.synthetic import population


def test_coach_interface_sur_signe_synthetique(tmp_path, monkeypatch):
    data = population(20, rng=0)
    np.savez(tmp_path / "synth.npz", **data)
    monkeypatch.setattr(al, "DATA", tmp_path)
    assert al.list_signs() == ["synth"]
    pack = al.build_coach("synth")
    assert not pack["loc"] and len(pack["demo"]) == 4 and pack["n_refs"] == 16
    g = next(iter(pack["demo"].values()))
    res = al.judge(pack["coach"], g)
    assert res["statut"] in al.VERDICTS and set(res["doigts"]) == {"pouce", "index", "majeur", "annulaire", "auriculaire"}
    assert 0 <= res["natifs_plus_loin"] <= 1 and len(res["composantes"]) == 5
    bad = al.degrade(g, "flexion_index", 60, pack["coach"].scorer.refs)
    assert al.judge(pack["coach"], bad)["p"] <= res["p"]
    assert al.judge(pack["coach"], g[:3])["statut"] == "abstention"
    al.hand_figure(bad, al.nearest_native(pack["coach"], bad))
    al.bar_figure(res["doigts"], "doigts")
    sevs, unit = al.severities("vitesse")
    assert 1 not in sevs and unit == "facteur"


def test_conseils_tries_et_lisibles():
    fort, legers = al.split_tips(["emplacement vertical : main trop haute en fin de geste (1.5 sigma)",
                                  "index : trop plie sur l'ensemble du geste (inhabituel pour ce doigt : 2.4 sigma)"])
    assert fort == ["Index : trop plié sur l'ensemble du geste (écart 2,4 ; normal jusqu'à 2)"]
    assert legers == ["Emplacement vertical : main trop haute en fin de geste (écart 1,5 ; normal jusqu'à 2)"]


def test_trou_de_detection_au_milieu(tmp_path):
    import pandas as pd
    rows = [dict(frame=f, type="right_hand", landmark_index=i, x=0.5, y=0.5, z=0.0)
            for f in list(range(0, 20)) + list(range(60, 80)) for i in range(21)]
    pd.DataFrame(rows).to_parquet(tmp_path / "v.parquet")
    assert al.detection_gaps(tmp_path / "v.parquet") == (40, 20, 59)


def test_main_vue_un_instant_avant_le_signe_ignoree(tmp_path):
    import pandas as pd
    def video(frames, name):
        rows = [dict(frame=f, type="right_hand", landmark_index=i, x=0.5, y=0.5, z=0.0) for f in frames for i in range(21)]
        pd.DataFrame(rows).to_parquet(tmp_path / name)
        return tmp_path / name
    # 9 images de preparation, trou de 33 images, puis le signe (146 images) : on garde le signe
    kept, info = al.keep_main_segment(video(list(range(14, 23)) + list(range(56, 202)), "a.parquet"), 10)
    assert kept is not None and info == (9, 56, 201)
    assert set(pd.read_parquet(kept).frame) == set(range(56, 202))
    # deux vrais morceaux de geste separes par un trou : refus
    kept, info = al.keep_main_segment(video(list(range(0, 40)) + list(range(80, 120)), "b.parquet"), 10)
    assert kept is None and info == (40, 40, 79)


def test_videos_webcam_comme_modeles(tmp_path):
    d = tmp_path / "drink"; d.mkdir()
    g = np.random.default_rng(0).normal(size=(12, 24, 3)).astype(np.float32)
    np.save(d / "train__P1__a.npy", g); np.save(d / "test__P9__b.npy", g)
    ref = al.load_citizen("drink", root=tmp_path)
    assert list(ref) == ["citizen_train__P1__a"] and ref["citizen_train__P1__a"].shape == (12, 22, 3)
    assert list(al.load_citizen("drink", ("test",), root=tmp_path)) == ["citizen_test__P9__b"]
    assert al.load_citizen("absent", root=tmp_path) == {}


def test_signe_seulement_webcam(tmp_path, monkeypatch):
    data = population(18, rng=2)
    d = tmp_path / "cit" / "apple"; d.mkdir(parents=True)
    for i, g in enumerate(data.values()):
        np.save(d / f"{'train' if i < 16 else 'test'}__P{i}__v.npy", g)
    monkeypatch.setattr(al, "CITIZEN", tmp_path / "cit")
    monkeypatch.setattr(al, "DATA", tmp_path)
    assert al.list_signs() == [] and al.list_signs(citizen=True) == ["apple"]
    pack = al.build_coach("apple")
    assert pack["source"] == "webcam" and pack["n_refs"] == 16 and pack["demo"] == {}
    assert al.judge(pack["coach"], list(data.values())[17])["statut"] in al.VERDICTS


def test_autre_main_ne_comble_pas_un_trou(tmp_path):
    import pandas as pd
    rows = [dict(frame=f, type="right_hand", landmark_index=i, x=0.5, y=0.5, z=0.0)
            for f in list(range(0, 40)) + list(range(80, 120)) for i in range(21)]
    rows += [dict(frame=f, type="left_hand", landmark_index=i, x=0.2, y=0.6, z=0.0)
             for f in range(0, 120) for i in range(21) if f % 3 == 0]        # autre main, vue par moments
    pd.DataFrame(rows).to_parquet(tmp_path / "v.parquet")
    kept, info = al.keep_main_segment(tmp_path / "v.parquet", 10)
    assert kept is None and info == (40, 40, 79)


def test_signe_kaggle_a_deux_mains(tmp_path, monkeypatch):
    from src.preprocessing import OTHER_REST
    rng = np.random.default_rng(0)
    hand = {k: rng.normal(size=(10, 21, 3)).astype(np.float32) for k in ("a", "b")}
    np.savez(tmp_path / "s.npz", **hand)
    np.savez(tmp_path / "s_loc.npz", **{k: np.zeros((10, 2), np.float32) for k in hand})
    np.savez(tmp_path / "s_face.npz", **{k: np.ones((10, 4), np.float32) for k in hand})
    np.savez(tmp_path / "s_other.npz", a=np.full((10, 4), 0.3, np.float32))   # b : sans fichier
    monkeypatch.setattr(al, "DATA", tmp_path)
    assert al.list_signs() == ["s"] and al.has_two_hands("s")
    d = al.load_sign_for_recognition("s", two_hands=True)
    assert d["a"].shape == (10, 26, 3) and np.allclose(d["a"][:, 24:, :2], 0.3)
    assert np.allclose(d["b"][:, 24, :2], OTHER_REST)
    assert al.load_sign_for_recognition("s")["a"].shape == (10, 24, 3)


def test_verdict_d_ensemble():
    ok = {"statut": "conforme"}
    assert al.overall_verdict(ok) == ("conforme", [])
    st, why = al.overall_verdict(ok, {"statut": "incertain", "conseils": ["autre main peu visible"]})
    assert st == "incertain" and "autre main" in why[0]
    st, why = al.overall_verdict(ok, None, "drink", "alarm")
    assert st == "incertain" and "drink" in why[0]                 # jamais « faute » sur la seule reconnaissance
    assert al.overall_verdict({"statut": "faute"}, None, "drink", "alarm")[0] == "faute"
    assert al.overall_verdict({"statut": "abstention"}, {"statut": "faute"})[0] == "abstention"

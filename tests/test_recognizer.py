"""Reconnaissance automatique du signe, sur deux signes synthetiques bien distincts."""
import numpy as np
import pytest
torch = pytest.importorskip("torch")
from src.recognizer import Recognizer
from src.synthetic import population
from src import degradations as dg
from src import app_logic as al


def _with_point(seqs, x):
    """Ajoute un 22e point (l'emplacement du poignet) a chaque sequence."""
    return [np.concatenate([s, np.full((len(s), 1, 3), x)], 1) for s in seqs]


def _two_signs(n, rng):
    a = list(population(n, rng=rng).values())
    b = [dg.finger_flexion(s, 70, finger="index", sign=1) for s in a]
    return {"ouvert": _with_point(a, 0.0), "index_plie": _with_point(b, 0.5)}


def test_reconnait_et_sauve(tmp_path):
    train = _two_signs(24, 0)
    rec = Recognizer.train(train, epochs=15, log=None)
    test = _two_signs(6, 1)
    good = sum(rec.predict(s)[0][0][0] == k for k, v in test.items() for s in v)
    assert good >= 10                                   # 12 gestes, 2 signes
    rec.save(tmp_path / "r.pt")
    rec2 = Recognizer.load(tmp_path / "r.pt")
    s = test["ouvert"][0]
    assert rec2.threshold == rec.threshold
    assert np.allclose(list(rec.proba(s).values()), list(rec2.proba(s).values()), atol=1e-5)
    out = al.recognize(rec2, s)
    assert [k for k, _ in out["top"]][0] in train and 0 <= out["top"][0][1] <= 1 and len(out["top"]) == 2
    assert al.recognize(rec2, s[:, :21]) is None        # sans les epaules : pas de reconnaissance
    assert al.load_recognizer(tmp_path / "absent.pt") is None


def test_synonymes_appris_comme_un_seul_signe():
    data = _two_signs(8, 2)
    data = {"cat": data["ouvert"][:4], "kitty": data["ouvert"][4:], "index_plie": data["index_plie"]}
    rec = Recognizer.train(data, epochs=1, log=None, width=0.5)
    assert rec.signs == ["cat", "index_plie"]
    assert len(rec.proba(data["kitty"][0])) == 2


def test_mouvement_et_points_du_visage(tmp_path):
    data = _two_signs(8, 3)
    data = {k: [np.concatenate([s, s[:, 21:22], s[:, 21:22]], 1) for s in v] for k, v in data.items()}
    rec = Recognizer.train(data, epochs=1, log=None, width=0.5)
    assert rec.motion and rec.n_points == 24
    rec.save(tmp_path / "r.pt")
    rec2 = Recognizer.load(tmp_path / "r.pt")
    assert rec2.motion and rec2.n_points == 24
    s = data["ouvert"][0]
    assert al.recognize(rec2, s[:, :22]) is None          # il manque les points du visage
    assert len(al.recognize(rec2, s)["top"]) == 2


def test_adaptation_aux_videos_perso(tmp_path):
    data = _two_signs(12, 4)
    rec = Recognizer.train(data, epochs=10, log=None)
    perso = {"ouvert": data["ouvert"][:2]}
    r2 = rec.adapt(perso, data, epochs=2, log=None)
    assert r2.n_perso == 2 and r2 is not rec and r2.signs == rec.signs
    al.save_perso("ouvert", data["ouvert"][0], root=tmp_path)
    got = al.list_perso(root=tmp_path)
    assert list(got) == ["ouvert"] and np.allclose(got["ouvert"][0], data["ouvert"][0])
    al.save_perso("index_plie", data["ouvert"][0], root=tmp_path)     # correction d'etiquette
    assert list(al.list_perso(root=tmp_path)) == ["index_plie"]
    assert al.perso_label(data["ouvert"][0], root=tmp_path) == "index_plie"
    al.save_perso("index_plie", data["ouvert"][0], root=tmp_path)     # pas de doublon
    assert len(al.list_perso(root=tmp_path)["index_plie"]) == 1
    np.save(tmp_path / "index_plie" / "20261218-090000.npy", data["ouvert"][0])   # ancien nom
    assert len(al.list_perso(root=tmp_path)["index_plie"]) == 1
    r2.save(tmp_path / "p.pt")
    assert Recognizer.load(tmp_path / "p.pt").n_perso == 2


def test_equilibre_des_signes():
    data = _two_signs(10, 5)
    data["ouvert"] = data["ouvert"][:3]                  # signe peu fourni
    rec = Recognizer.train(data, epochs=1, log=None, width=0.5, balance=1.0)
    assert rec.signs == ["index_plie", "ouvert"]


def test_plusieurs_reseaux(tmp_path):
    data = _two_signs(10, 5)
    rec = Recognizer.train(data, epochs=2, log=None, width=0.5, members=2)
    seq = data["ouvert"][0]
    p = rec.proba(seq)
    assert abs(sum(p.values()) - 1) < 1e-4
    rec.save(tmp_path / "m.pt")
    rec2 = Recognizer.load(tmp_path / "m.pt")
    assert abs(rec2.proba(seq)["ouvert"] - p["ouvert"]) < 1e-5
    assert rec2.adapt({"ouvert": data["ouvert"][:2]}, data, epochs=1, log=None).signs == rec.signs


def test_deux_mains_autre_main_cachee():
    from src.recognizer import _augment
    from src.preprocessing import OTHER_REST
    rng = np.random.default_rng(0)
    f = np.ones((20, 32), np.float32)
    hidden = 0
    for _ in range(200):
        g = _augment(f, rng, 10)
        hidden += np.allclose(g[:, -4:], np.array(OTHER_REST * 2), atol=0.5) and not np.allclose(g[:, -4:], 1, atol=0.5)
    assert 30 < hidden < 100                     # environ 30 % des exemples


def test_entrainement_robuste_aux_signeurs():
    data = _two_signs(10, 5)
    rec = Recognizer.train(data, epochs=2, log=None, width=0.5, robust=True)
    assert rec.predict(data["ouvert"][0])[0][0][0] in rec.signs
    from src.recognizer import _style
    rng = np.random.default_rng(0)
    f = np.zeros((10, 32), np.float32); f[:, -4:] = (0.0, 1.5, 0.0, 1.5)
    g = _style(f, rng, 10, np.r_[np.ones(28), np.zeros(4)].astype(np.float32))
    assert np.allclose(g[:, -4:], f[:, -4:])                     # autre main au repos inchangee
    assert np.allclose(g - g[0], 0) and not np.allclose(g[:, :22], 0)   # decalage constant dans le temps

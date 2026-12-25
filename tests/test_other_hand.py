import numpy as np
from src.preprocessing import OTHER_REST
from src.other_hand import OtherHandJudge


def _seq(rng, two=True):
    T = int(rng.integers(25, 40)); t = np.linspace(0, 1, T)
    s = np.zeros((T, 26, 3), np.float32)
    s[:, :21] = rng.normal(0, .02, (T, 21, 3)) + np.linspace(0, 1, 21)[None, :, None] * np.sin(3 * t)[:, None, None] * 0.3
    s[:, 21, :2] = np.stack([0.2 + 0.2 * np.sin(4 * t), 0.3 + 0.1 * t], 1)
    if two:
        s[:, 24, :2] = np.stack([-0.2 + 0.15 * np.sin(4 * t), 0.5 * np.ones(T)], 1) + rng.normal(0, .05, 2)
        s[:, 25, :2] = s[:, 24, :2] + [0, -0.2]
    else:
        s[:, 24:26, :2] = OTHER_REST
    return s


def test_autre_main_jugee_seulement_pour_les_signes_a_deux_mains():
    rng = np.random.default_rng(0)
    j = OtherHandJudge().fit([_seq(rng) for _ in range(20)])
    assert j.active
    bad = _seq(rng); bad[:, 24:26, :2] = OTHER_REST
    res = j.judge(bad)
    assert res["statut"] == "faute" and "peu visible" in res["conseils"][0]
    assert j.judge(_seq(rng))["p"] > j.judge(bad)["p"]
    one = OtherHandJudge().fit([_seq(rng, two=False) for _ in range(20)])
    assert not one.active and one.judge(_seq(rng))["statut"] == "non_jugee"


def test_version_familles(tmp_path, monkeypatch):
    from src.other_hand import OtherHandJudge2
    from src import app_logic as al
    rng = np.random.default_rng(0)
    refs = [_seq(rng) for _ in range(20)]
    j = OtherHandJudge2().fit(refs)
    bad = _seq(rng); bad[:, 24:26, :2] = OTHER_REST
    res = j.judge(bad)
    assert res["statut"] != "conforme" and "peu visible" in res["conseils"][0]
    moved = _seq(rng); moved[:, 24:26, 1] += 0.6
    assert "mal placée" in j.judge(moved)["conseils"][0]
    d = tmp_path / "boxing"; d.mkdir()
    for i, r in enumerate(refs):
        np.save(d / f"train__P{i}__v{i}.npy", r)
    monkeypatch.setattr(al, "CITIZEN2", tmp_path)
    assert al.build_other_hand("boxing") is not None and al.build_other_hand("absent") is None

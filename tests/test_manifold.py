import numpy as np
from src import degradations as dg
from src.features import hand_features, FEATURE_NAMES
from src.manifold import ManifoldScorer, COMPONENTS
from src.synthetic import population, wave

SEQ = wave(T=30, rng=1)


def test_angles_insensibles_a_la_camera_et_a_la_taille():
    f = hand_features(SEQ)
    assert f.shape == (30, len(FEATURE_NAMES) - 2)      # sans emplacement : 22 angles
    assert np.allclose(hand_features(dg.camera_roll(SEQ, 30)), f, atol=1e-4)
    assert np.allclose(hand_features(dg.scale(SEQ, 1.7)), f, atol=1e-4)


def test_angles_voient_la_flexion():
    f0, f1 = hand_features(SEQ, smooth=1), hand_features(dg.finger_flexion(SEQ, 30, finger="index"), smooth=1)
    idx = [k for k, n in enumerate(FEATURE_NAMES) if n.startswith("index : flexion")]
    delta = np.degrees(f1[:, idx].sum(1) - f0[:, idx].sum(1))
    sens = np.sign(f0[:, idx].sum())                 # plier plus = dans le sens deja plie
    assert np.allclose(delta * sens, 30, atol=0.5)
    autres = [k for k, n in enumerate(FEATURE_NAMES) if n.startswith("majeur")]
    assert np.allclose(f1[:, autres], f0[:, autres], atol=1e-5)


def test_zone_normale_detecte_les_fautes_temporelles():
    data = population(16, rng=0)
    tests = dict(list(data.items())[:2]); refs = dict(list(data.items())[2:])
    s = ManifoldScorer().fit(refs)
    assert set(s.components_z(SEQ)) == set(COMPONENTS)
    for g in tests.values():
        b0 = s.badness(g)
        assert s.badness(dg.hesitation(g, 0.6)) > b0 + 1
        assert s.badness(dg.truncation(g, 0.5)) > b0 + 1
        assert s.badness(dg.amplitude_loss(g, 0.8)) > b0 + 1
        assert abs(s.badness(dg.camera_roll(g, 30)) - b0) < 1e-3
    tips = s.explain(dg.finger_flexion(tests["synth_00"], 60, finger="majeur"))
    assert any("majeur" in t and "trop plie" in t for t in tips)


def test_garde_fou_sequence_trop_courte():
    data = population(12, rng=0)
    s = ManifoldScorer().fit(data)
    assert s.can_judge(SEQ)[0]
    ok, why = s.can_judge(SEQ[:5])
    assert not ok and "trop courte" in why


def test_orientation_main_vue_mais_pas_camera():
    f0 = hand_features(SEQ)
    k = FEATURE_NAMES.index("rotation laterale")
    assert np.abs(hand_features(dg.wrist_rotation(SEQ, 30))[:, k] - f0[:, k]).mean() > np.radians(10)
    assert np.allclose(hand_features(dg.camera_roll(SEQ, 30))[:, k], f0[:, k], atol=1e-4)


def test_v3_juge_chaque_doigt_a_sa_propre_echelle():
    from src.manifold import FingerManifoldScorer, finger_curls
    data = population(16, rng=0)
    tests = dict(list(data.items())[:2]); refs = dict(list(data.items())[2:])
    s = FingerManifoldScorer().fit(refs)
    assert len(s.train_badness) == len(refs) and s.loc_scale.shape == (len(FEATURE_NAMES) - 2 + 5,)
    assert finger_curls(np.zeros((4, 22))).shape == (4, 5)
    for g in tests.values():
        b0 = s.badness(g)
        assert s.badness(dg.finger_flexion(g, 60, finger="index", sign=1.0)) > b0 + 1
        assert abs(s.badness(dg.camera_roll(g, 30)) - b0) < 1e-3       # nuisance : inchange
    rep = s.finger_report(dg.finger_flexion(tests["synth_00"], 60, finger="index", sign=1.0))
    assert max(rep, key=lambda n: rep[n][0]) == "index" and rep["index"][1] > 0
    assert any(t.startswith("index : trop plie") for t in s.explain(
        dg.finger_flexion(tests["synth_00"], 60, finger="index", sign=1.0)))


def test_pauses_avant_apres_le_signe_ne_sont_pas_une_hesitation():
    """Video perso : on attend avant de signer, on signe lentement, on attend apres."""
    from src.manifold import FingerManifoldScorer
    data = population(16, rng=0)
    tests = dict(list(data.items())[:2]); refs = dict(list(data.items())[2:])
    s = FingerManifoldScorer().fit(refs)
    for g in tests.values():
        slow = dg.speed(g, 0.4)
        x = np.concatenate([np.repeat(slow[:1], len(g), 0), slow, np.repeat(slow[-1:], len(g), 0)])
        a, b = s.window(x)
        assert a >= len(g) - 3 and b <= len(x) - len(g) + 3          # pauses retirees
        assert s.components_z(x)["rythme"] < 2

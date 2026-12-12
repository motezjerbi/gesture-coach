import numpy as np
import pytest
from src import degradations as dg
from src.synthetic import wave

SEQ = wave(T=30, rng=1)
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12)]


def bone_lengths(s):
    return np.stack([np.linalg.norm(s[:, a] - s[:, b], axis=1) for a, b in BONES], 1)


@pytest.mark.parametrize("name", list(dg.CATALOG))
def test_severite_neutre_ne_change_rien(name):
    neutral = dg.CATALOG[name][2][0]
    out = dg.apply(name, SEQ, neutral, rng=0)
    assert out.shape == SEQ.shape
    assert np.allclose(out, SEQ, atol=1e-5)


@pytest.mark.parametrize("finger", list(dg.FINGER_CHAINS))
def test_flexion_garde_les_os_et_rapproche_le_bout(finger):
    out = dg.finger_flexion(SEQ, 40, finger=finger)
    assert np.allclose(bone_lengths(out), bone_lengths(SEQ), atol=1e-4)
    tip = dg.FINGER_CHAINS[finger][-1]
    assert (np.linalg.norm(out[:, tip], axis=1) < np.linalg.norm(SEQ[:, tip], axis=1)).mean() > 0.9
    others = [j for j in range(21) if j not in dg.FINGER_CHAINS[finger][1:]]
    assert np.allclose(out[:, others], SEQ[:, others])


def test_flexion_croissante():
    tip = 8
    d = [np.linalg.norm(dg.finger_flexion(SEQ, a)[:, tip], axis=1).mean() for a in [0, 15, 30, 45]]
    assert all(x > y for x, y in zip(d, d[1:]))


def test_rotation_conserve_les_distances():
    out = dg.wrist_rotation(SEQ, 35)
    assert np.allclose(np.linalg.norm(out, axis=2), np.linalg.norm(SEQ, axis=2), atol=1e-5)


def test_vitesse_change_la_duree():
    assert len(dg.speed(SEQ, 2.0)) == 15
    assert len(dg.speed(SEQ, 0.5)) == 60


def test_hesitation_et_inacheve():
    assert len(dg.hesitation(SEQ, 0.4)) == 42
    assert len(dg.truncation(SEQ, 0.5)) == 15


def test_tremblement_amplitude():
    small = np.abs(dg.tremor(SEQ, 0.02, rng=0) - SEQ).mean()
    big = np.abs(dg.tremor(SEQ, 0.2, rng=0) - SEQ).mean()
    assert big > 5 * small

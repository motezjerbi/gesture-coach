import numpy as np
from src.reliability import conformal_p, jitter_index, ReliableCoach
from src.manifold import ManifoldScorer
from src.synthetic import population
from src import degradations as dg


def test_p_valeur_conforme():
    cal = np.arange(1, 20)                 # 19 valeurs de calibration
    assert conformal_p(100, cal) == 1 / 20
    assert conformal_p(0, cal) == 1.0


def test_garantie_fausses_alarmes_sur_donnees_echangeables():
    # sous echangeabilite, P(p <= a) <= a : on le verifie empiriquement
    rng = np.random.default_rng(0)
    hits = []
    for _ in range(2000):
        x = rng.normal(size=40)
        hits.append(conformal_p(x[0], x[1:]) <= 0.1)
    assert np.mean(hits) <= 0.1 + 0.02


def test_coach_abstient_sur_video_tres_bruitee():
    data = population(24, rng=0)
    keys = list(data)
    coach = ReliableCoach(ManifoldScorer()).fit({k: data[k] for k in keys[4:]})
    g = data[keys[0]]
    assert jitter_index(dg.jitter(g, 0.08, 0)) > jitter_index(g)
    assert coach.judge(dg.jitter(g, 0.08, 0))["statut"] == "abstention"
    assert coach.judge(g[:3])["statut"] == "abstention"            # trop court
    assert coach.judge(dg.hesitation(g, 0.8))["statut"] in {"faute", "incertain"}

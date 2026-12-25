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


def test_geste_entier_juge_par_passages():
    from src.reliability import ReliableCoach, long_version
    from src.manifold import FingerManifoldScorer
    from src.synthetic import population
    data = population(24, rng=0)
    keys = list(data)
    coach = ReliableCoach(FingerManifoldScorer()).fit({k: data[k] for k in keys[3:]})
    assert coach.cal_long is not None and len(coach.cal_long) > 20
    g = data[keys[0]]
    x = long_version(g, np.random.default_rng(1))
    r = coach.judge(x)
    assert r["n_passages"] > 1 and r["passage"] is not None
    assert coach.judge(g)["n_passages"] == 1               # geste court : juge d'un bloc
    old = ReliableCoach(FingerManifoldScorer(), mode="meilleur").fit({k: data[k] for k in keys[3:]})
    assert old.cal_long is None and old.judge(x)["n_passages"] == 1


def test_controle_par_aspect():
    from src.manifold import FingerManifoldScorer
    data = population(30, rng=1)
    keys = list(data)
    coach = ReliableCoach(FingerManifoldScorer(), aspects=True).fit({k: data[k] for k in keys[:24]})
    assert set(coach.cal_aspects) >= {"court"}
    good = data[keys[25]]
    r = coach.judge(good)
    assert r["statut"] in ("conforme", "incertain", "faute") and 0 < r["p"] <= 1
    bad = dg.finger_flexion(good, 70, finger="index", sign=1)
    assert coach.judge(bad)["p"] <= r["p"]


def test_faute_possible_avec_peu_de_references():
    # 18 references : la plus petite p-valeur est 1/19 = 0,053 > 0,05 ; avant, « faute » etait
    # impossible. Un geste plus loin que tous les natifs doit etre une faute.
    from src.reliability import ReliableCoach
    from src.manifold import FingerManifoldScorer
    from src.synthetic import population
    from src import app_logic as al
    refs = population(18, rng=0)
    coach = ReliableCoach(FingerManifoldScorer(), mode="court").fit(refs)
    g = next(iter(refs.values()))
    r = coach.judge(al.degrade(g, "flexion_index", 90, coach.scorer.refs))
    assert abs(r["p"] - 1 / 19) < 1e-9 and r["statut"] == "faute"


def test_tests_orientes():
    from src.reliability import ReliableCoach
    from src.manifold import FingerManifoldScorer
    from src.synthetic import population
    from src import app_logic as al
    refs = population(18, rng=0)
    c = ReliableCoach(FingerManifoldScorer(), short_folds="loo", directional=True).fit(refs)
    assert set(c.dir_cal) == {"court", "long"} and len(c.dir_cal["court"]["m"]) == 18
    g = next(iter(refs.values()))
    r_bad = c.judge(al.degrade(g, "flexion_index", 90, c.scorer.refs))
    assert r_bad["p"] <= c.judge(g)["p"] and "direction" in r_bad

import numpy as np
from src import benchmark
from src.compare import dtw
from src.scorers import SingleExpertDTW, KNearestDTW
from src.synthetic import population


def test_dtw_identique_vaut_zero():
    s = population(1, rng=3)["synth_00"]
    d, path = dtw(s, s)
    assert d == 0 and path == [(i, i) for i in range(len(s))]


def test_spearman():
    assert benchmark._spearman([0, 1, 2, 3], [1, 2, 5, 9]) == 1
    assert benchmark._spearman([0, 1, 2, 3], [9, 5, 2, 1]) == -1
    assert benchmark._spearman([0, 1, 2], [1, 1, 1]) == 0


def test_scoreurs_et_banc_sur_synthetique():
    data = population(10, rng=0)
    tests = dict(list(data.items())[:2]); refs = dict(list(data.items())[2:])
    scorers = [SingleExpertDTW().fit(refs), KNearestDTW(k=3).fit(refs)]
    for s in scorers:
        sc = s.score(tests["synth_00"])
        assert 0 <= sc <= 100
    rows = sum((benchmark.run(s, tests, names=["flexion_majeur", "echelle"]) for s in scorers), [])
    summ = benchmark.summarize(rows, {s.name: s.pop_std for s in scorers})
    assert len(summ) == 4
    for line in summ:
        if line["type"] == "faute":
            assert line["spearman"] > 0.8        # plier un doigt doit degrader le score
        else:
            assert line["derive"] < 1e-3         # l'echelle est neutralisee par la normalisation
    assert "verdict" in benchmark.to_markdown(summ)

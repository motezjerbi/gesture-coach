import numpy as np
from src.recognizer import Recognizer
from src.neighbors import NeighborVote
from test_recognizer import _two_signs


def test_vote_des_voisins():
    data = _two_signs(10, 5)
    rec = Recognizer.train(data, epochs=2, log=None, width=0.5)
    nv = NeighborVote(rec, data)
    g = data["ouvert"][0]
    pk = nv.knn_proba(g)
    assert abs(pk.sum() - 1) < 1e-6 and rec.signs[int(np.argmax(pk))] == "ouvert"
    p = nv.proba(g, 0.5)
    assert abs(sum(p.values()) - 1) < 1e-5
    assert nv.predict(g, 1.0)[0][0][0] == "ouvert"

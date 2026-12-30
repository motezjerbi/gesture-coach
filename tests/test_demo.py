import json

import cv2
import numpy as np
import pytest

pytest.importorskip("torch")
from src import actions as A, demo
from test_actions import FakeModel, make_video


def donnees(html):
    return json.loads(html.split('id="data">')[1].split("</script>")[0])


def test_page_autonome(tmp_path):
    v = make_video(tmp_path / "v.avi", n=300)
    html = demo.page([demo.scene(v, A.analyse(v, FakeModel()), "</script><b>titre")], True)
    d = donnees(html)
    s = d["scenes"][0]
    assert s["titre"] == "</script><b>titre" and d["reentraine"]
    assert s["video"].startswith("data:video/webm;base64,")
    assert s["personnes"][0]["moments"][0]["type"] == "tel"
    assert [e["alerte"] for e in s["journal"]] == [True]
    assert s["journal"][0]["image"].startswith("data:image/jpeg")
    assert all(b is None or all(0 <= x <= 1 for x in b) for b in s["personnes"][0]["boites"])


def test_page_sans_personne(tmp_path):
    class Personne(FakeModel):
        def detect(self, img):
            return np.zeros((0, 4)), np.zeros(0)
    v = make_video(tmp_path / "v.avi")
    s = donnees(demo.page([demo.scene(v, A.analyse(v, Personne()), "vide")], False))["scenes"][0]
    assert s["personnes"] == [] and s["journal"] == []


@pytest.mark.parametrize("lab, k", [("telephoner", "tel"), (A.PHONE, "tel"), ("lire", "lire"), (A.OTHER, "rien"),
                                    (A.UNSURE, "doute"), ("boire", "autre")])
def test_couleur_par_action(lab, k):
    assert demo.kind(lab) == k

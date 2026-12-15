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

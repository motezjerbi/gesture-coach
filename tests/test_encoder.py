import numpy as np
import pytest

torch = pytest.importorskip("torch")
from src.encoder import train_encoder, EncoderScorer, save, load, seq_features
from src.synthetic import population
from src import degradations as dg


def test_encodeur_entraine_et_note(tmp_path):
    data = population(14, rng=0)
    seqs = list(data.values())
    model, hist = train_encoder(seqs, epochs=2, batch=8, dim=16, layers=1, log=lambda *_: None)
    assert len(hist) == 2 and np.isfinite(hist[-1]["recon"])
    emb = model.embed(seq_features(seqs[0]))
    assert emb.shape == (len(seqs[0]), 16)
    save(model, tmp_path / "m.pt")
    model2 = load(tmp_path / "m.pt")
    assert np.allclose(model2.embed(seq_features(seqs[0])), emb, atol=1e-5)
    s = EncoderScorer(model2).fit(dict(list(data.items())[2:]))
    g = seqs[0]
    assert 0 <= s.score(g) <= 100
    assert s.badness(dg.hesitation(g, 0.6)) > s.badness(g)     # le rythme reste mesure sur les angles

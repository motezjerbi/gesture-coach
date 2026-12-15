"""Format de la video (portrait / paysage) : la main ne doit pas etre deformee."""
import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from estimate_aspect import estimate
from src.synthetic import wave


def test_estimation_du_format_retrouve_un_ecrasement_connu():
    s = wave(T=40, rng=1)
    assert abs(estimate(s) - 1.0) <= 0.1               # main non deformee
    t = s.copy(); t[..., 0] *= 0.5                     # x ecrase de moitie (video en paysage)
    assert abs(estimate(t) - 2.0) <= 0.2               # il faut multiplier x par ~2

# Tests rapides sur signal synthétique : pas besoin du dataset.  Lancer : pytest
import numpy as np
import pytest

from rppg.methodes import METHODE_FN, bpm_fft
from rppg.video import degrader

FS = 30.0


def signal_synthetique(bpm=72, duree=20, seed=0):
    t = np.arange(int(duree * FS)) / FS
    rng = np.random.default_rng(seed)
    pouls = np.sin(2 * np.pi * bpm / 60 * t)
    base = np.array([150.0, 110.0, 90.0])
    ampl = np.array([0.3, 0.8, 0.15])            # le pouls est surtout visible dans le vert
    return base + np.outer(pouls, ampl) + rng.normal(0, 0.05, (len(t), 3))


@pytest.mark.parametrize("methode", list(METHODE_FN))
def test_bpm_retrouve(methode):
    rgb = signal_synthetique(bpm=72)
    bpm, snr = bpm_fft(METHODE_FN[methode](rgb, FS), FS)
    assert abs(bpm - 72) < 2
    assert snr > 0


@pytest.mark.parametrize("cond", ["original", "faible_lumiere", "variation_lumiere", "mouvement"])
def test_degrader_garde_la_forme(cond):
    img = np.full((120, 160, 3), 128, np.uint8)
    out = degrader(img, cond, 5, FS)
    assert out.shape == img.shape and out.dtype == np.uint8

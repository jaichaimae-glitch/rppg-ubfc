# Le bilan d'une vidéo doit retrouver le pouls, et rien n'est renvoyé si le visage manque trop souvent
import os
import sys

import numpy as np
import pytest

pytest.importorskip("tkinter")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "demo"))
import interface  # noqa: E402


def _video(bpm=76, duree=24):
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(1 / 33, 1 / 22, int(duree * 27)))
    p = np.sin(2 * np.pi * bpm / 60 * t)
    return t, 120 + np.outer(p, [0.25, 0.5, 0.15]) + rng.normal(0, 0.05, (len(t), 3))


def test_bilan_video():
    t, rgb = _video()
    lignes = interface.analyser_video(t, rgb, None)
    for m in interface.METHODES:
        bpm, part = interface.resumer(lignes, m)
        assert abs(bpm - 76) < 3 and part > 0.5, m


def test_visage_absent():
    t, rgb = _video()
    rgb[: int(0.6 * len(rgb))] = np.nan
    assert interface.analyser_video(t, rgb, None) is None

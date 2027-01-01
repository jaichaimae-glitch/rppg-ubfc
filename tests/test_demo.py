# La démo doit retrouver le pouls même si les images arrivent à intervalles irréguliers (webcam réelle)
import importlib.util
import os

import numpy as np

CHEMIN = os.path.join(os.path.dirname(__file__), "..", "demo", "demo_webcam.py")
spec = importlib.util.spec_from_file_location("demo_webcam", CHEMIN)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


def _signal_irregulier(bpm=72, duree=12, graine=0):
    rng = np.random.default_rng(graine)
    dt = rng.uniform(1 / 33, 1 / 20, int(duree * 30))       # 20 à 33 images/s, irrégulier
    t = np.cumsum(dt)
    p = np.sin(2 * np.pi * bpm / 60 * t)
    rgb = 120 + np.outer(p, [0.25, 0.5, 0.15]) + rng.normal(0, 0.05, (len(t), 3))
    return t, rgb


def test_bpm_avec_horodatages_irreguliers():
    t, rgb = _signal_irregulier(bpm=72)
    lignes = demo.estimer(list(t), list(rgb), 10.0, {})
    for d in lignes:
        assert abs(d["bpm_est"] - 72) < 3, d["methode"]


def test_regle_sans_classifieur():
    t, rgb = _signal_irregulier(bpm=90, graine=1)
    lignes = demo.estimer(list(t), list(rgb), 10.0, {})
    assert demo.juger(lignes, None) == [1.0, 1.0, 1.0]


def test_visage_perdu():
    t, rgb = _signal_irregulier()
    rgb[: int(0.9 * len(rgb))] = np.nan
    assert demo.estimer(list(t), list(rgb), 10.0, {}) is None


def test_regle_simple_reste_prudente():
    # Du bruit pur (aucun pouls) ne doit presque jamais être jugé fiable
    fiables = []
    for graine in range(40):
        t, rgb = _signal_irregulier(graine=graine)
        rgb = 120 + np.random.default_rng(graine).normal(0, 0.3, rgb.shape)
        fiables += demo.juger(demo.estimer(list(t), list(rgb), 10.0, {}), None)
    assert np.mean(fiables) < 0.1

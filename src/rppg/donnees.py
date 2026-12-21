# donnees.py : lecture du dataset UBFC-rPPG DATASET_2 (repris du notebook, section 4)
import glob
import os
import re

import cv2
import numpy as np

HR_MIN, HR_MAX = 40, 180   # BPM plausibles pour la référence oxymètre


def lister_sujets(data_dir):
    """Dossiers subjectN valides (vid.avi + ground_truth.txt), triés par numéro."""
    dossiers = glob.glob(os.path.join(data_dir, "subject*"))
    valides = [d for d in dossiers
               if os.path.exists(os.path.join(d, "vid.avi"))
               and os.path.exists(os.path.join(d, "ground_truth.txt"))]
    return sorted(valides, key=lambda d: int(re.findall(r"\d+", os.path.basename(d))[0]))


def lire_verite_terrain(chemin_txt):
    """Lit ground_truth.txt : ligne 1 = PPG, ligne 2 = BPM de l'oxymètre, ligne 3 = temps.

    Les BPM hors [HR_MIN, HR_MAX] (ex. 1 BPM pour subject11) sont remplacés par NaN.
    """
    with open(chemin_txt) as f:
        lignes = [np.array(l.split(), dtype=float) for l in f.read().strip().splitlines()]
    ppg, hr, t = lignes[0], lignes[1], lignes[2]
    if np.median(np.diff(t)) > 1:   # certains fichiers donnent le temps en ms
        t = t / 1000.0
    hr_valide = (hr >= HR_MIN) & (hr <= HR_MAX)
    hr = np.where(hr_valide, hr, np.nan)
    return {"ppg": ppg, "hr": hr, "t": t - t[0], "pct_invalide": 100 * (1 - hr_valide.mean())}


def infos_video(chemin_avi):
    """(fps, nombre d'images, largeur, hauteur) d'une vidéo."""
    cap = cv2.VideoCapture(chemin_avi)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n, w, h

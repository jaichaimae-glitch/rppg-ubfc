# Démo live : pouls (BPM) en direct depuis la webcam, avec le classifieur de fiabilité du notebook.
#
#   python demo/demo_webcam.py                          # webcam 0, MediaPipe, POS
#   python demo/demo_webcam.py --methode CHROM --csv mesures.csv
#   python demo/demo_webcam.py --source ma_video.mp4    # rejouer une vidéo enregistrée
#
# Chaîne (identique au notebook) : visage (MediaPipe) -> ROI front + joues -> RGB moyen
#   -> fenêtre glissante de 10 s rééchantillonnée à 30 Hz sur les HORODATAGES RÉELS des images
#   -> VERT / CHROM / POS -> FFT -> BPM + indicateurs -> forêt aléatoire (fiable / non fiable).
# Le BPM est recalculé chaque seconde. Touches : q = quitter, m = changer de méthode.
import argparse
import collections
import csv
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rppg.methodes import METHODE_FN, bpm_fft, interpoler_nan, ratio_pics, signal_combine  # noqa: E402
from rppg.video import NOMS_ROI, creer_detecteur  # noqa: E402

URL_MODELE = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
              "face_landmarker/float16/latest/face_landmarker.task")
FS = 30.0                    # fréquence de la grille régulière (Hz)
METHODES = list(METHODE_FN)  # VERT, CHROM, POS
INDICATEURS = ["snr_db", "ratio_pics", "accord_methodes", "delta_bpm", "lum_moy", "var_lum", "pct_manquant"]
# Règle simple, utilisée sans classifieur. Seuil de SNR choisi sur les 2 388 fenêtres d'UBFC :
# 97,5 % des fenêtres acceptées sont justes à 5 BPM près et 71,9 % des fenêtres justes sont acceptées.
SNR_MIN, ECART_MAX = -1.0, 5.0
COULEURS_ROI = {"front": (0, 200, 255), "joue_g": (0, 255, 0), "joue_d": (255, 120, 0)}


def charger_classifieur(chemin):
    # Modèle sauvé par la section 10 bis du notebook : {"modele", "colonnes", "seuil_bpm"}
    if not chemin or not os.path.exists(chemin):
        print(f"Classifieur introuvable ({chemin}) : règle simple à la place "
              f"(SNR > {SNR_MIN:g} dB et moins de {ECART_MAX:.0f} BPM d'écart à la médiane).")
        return None
    import joblib
    clf = joblib.load(chemin)
    print(f"Classifieur chargé : {chemin} (fiable = erreur < {clf['seuil_bpm']} BPM)")
    return clf


def moyenne_rgb(img_rgb, rois):
    # RGB moyen de chaque ROI puis moyenne pondérée par le nombre de pixels (comme le notebook)
    ech = {}
    for nom in NOMS_ROI:
        masque = np.zeros(img_rgb.shape[:2], np.uint8)
        cv2.fillConvexPoly(masque, rois[nom], 255)
        ech[nom] = np.array([cv2.mean(img_rgb, mask=masque)[:3]])
        ech[f"npix_{nom}"] = np.array([np.count_nonzero(masque)])
    return signal_combine(ech)[0]


def estimer(temps, valeurs, fenetre, precedent):
    # Rééchantillonne les `fenetre` dernières secondes sur une grille régulière à 30 Hz (à partir des
    # horodatages réels), puis calcule pour chaque méthode le BPM et les indicateurs du classifieur.
    t = np.asarray(temps, dtype=float)
    v = np.asarray(valeurs, dtype=float)
    garde = t >= t[-1] - fenetre
    t, v = t[garde], v[garde]
    manquant = np.isnan(v[:, 0])
    if manquant.mean() > 0.5:
        return None
    grille = np.arange(t[-1] - fenetre, t[-1], 1 / FS)
    v = interpoler_nan(v)
    rgb = np.stack([np.interp(grille, t, v[:, c]) for c in range(3)], 1)
    g = rgb[:, 1]
    lignes = []
    for m in METHODES:
        s = METHODE_FN[m](rgb, FS)
        bpm, snr = bpm_fft(s, FS)
        lignes.append({"methode": m, "bpm_est": bpm, "snr_db": snr, "ratio_pics": ratio_pics(s, FS),
                       "lum_moy": g.mean(), "var_lum": g.std() / (g.mean() + 1e-9),
                       "pct_manquant": 100 * manquant.mean(), "signal": s})
    med = np.median([d["bpm_est"] for d in lignes])
    for d in lignes:
        d["accord_methodes"] = abs(d["bpm_est"] - med)
        d["delta_bpm"] = abs(d["bpm_est"] - precedent.get(d["methode"], d["bpm_est"]))
    return lignes


def juger(lignes, clf):
    # Probabilité « fiable » pour chaque méthode (mêmes colonnes que lors de l'entraînement)
    if clf is None:
        return [1.0 if (d["snr_db"] > SNR_MIN and d["accord_methodes"] < ECART_MAX) else 0.0
                for d in lignes]
    import pandas as pd
    X = pd.DataFrame([{k: d[k] for k in INDICATEURS} for d in lignes])
    X["ratio_pics"] = np.log10(X["ratio_pics"])
    for m in METHODES:
        X[f"methode_{m}"] = [float(d["methode"] == m) for d in lignes]
    X = X.reindex(columns=clf["colonnes"], fill_value=0.0)
    return list(clf["modele"].predict_proba(X)[:, 1])


def dessiner_signal(img, s, couleur):
    # Courbe du signal de pouls (5 dernières secondes) en bas de l'image
    h, w = img.shape[:2]
    s = s[-int(5 * FS):]
    s = (s - s.mean()) / (s.std() + 1e-9)
    x = np.linspace(20, w - 20, len(s))
    y = h - 60 - 18 * np.clip(s, -2.5, 2.5)
    cv2.rectangle(img, (10, h - 115), (w - 10, h - 5), (30, 30, 30), -1)
    cv2.polylines(img, [np.stack([x, y], 1).astype(np.int32)], False, couleur, 2)


def texte(img, msg, pos, couleur, echelle=0.7, epais=2):
    cv2.putText(img, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, echelle, (0, 0, 0), epais + 3)
    cv2.putText(img, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, echelle, couleur, epais)


def main():
    ap = argparse.ArgumentParser(description="rPPG en direct depuis la webcam")
    ap.add_argument("--source", default="0", help="numéro de webcam (0, 1…) ou chemin d'une vidéo")
    ap.add_argument("--moteur", default="mediapipe", choices=["mediapipe", "haar"])
    ap.add_argument("--modele", default="face_landmarker.task", help="modèle MediaPipe (téléchargé s'il manque)")
    ap.add_argument("--classifieur", default=os.path.join("resultats", "classifieur_fiabilite.joblib"))
    ap.add_argument("--methode", default="POS", choices=METHODES, help="méthode affichée en grand")
    ap.add_argument("--fenetre", type=float, default=10.0, help="durée de la fenêtre d'analyse (s)")
    ap.add_argument("--largeur", type=int, default=640, help="largeur de traitement (px)")
    ap.add_argument("--csv", default=None, help="enregistre chaque estimation dans ce fichier")
    ap.add_argument("--sans-fenetre", action="store_true", help="pas d'affichage, résultats dans la console")
    a = ap.parse_args()

    if a.moteur == "mediapipe" and not os.path.exists(a.modele):
        print("Téléchargement du modèle MediaPipe…")
        urllib.request.urlretrieve(URL_MODELE, a.modele)
    clf = charger_classifieur(a.classifieur)
    det = creer_detecteur(a.moteur, a.modele)

    webcam = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source) if webcam else a.source)
    if not cap.isOpened():
        sys.exit(f"Impossible d'ouvrir la source vidéo {a.source}")
    if webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    fichier_csv, journal = None, None
    if a.csv:
        fichier_csv = open(a.csv, "w", newline="")
        journal = csv.writer(fichier_csv)
        journal.writerow(["t_s", "methode", "bpm", "snr_db", "proba_fiable"])

    temps = collections.deque()        # horodatage réel de chaque image (s)
    valeurs = collections.deque()      # RGB moyen (NaN si visage perdu)
    precedent, resultat = {}, None
    methode = a.methode
    t0 = time.perf_counter()
    t_calc = -1.0
    ips = collections.deque(maxlen=30)
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        # Horloge : temps réel pour la webcam (sa fréquence varie avec la lumière),
        # horodatage du fichier pour une vidéo enregistrée
        t = time.perf_counter() - t0 if webcam else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if temps and t <= temps[-1]:
            continue
        ips.append(t)
        if bgr.shape[1] != a.largeur:
            bgr = cv2.resize(bgr, (a.largeur, int(bgr.shape[0] * a.largeur / bgr.shape[1])))
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rois = det.roi(img)
        if rois is not None:
            valeurs.append(moyenne_rgb(img, rois))
            for nom, poly in rois.items():
                cv2.polylines(bgr, [poly], True, COULEURS_ROI[nom], 1)
        else:
            valeurs.append(np.full(3, np.nan))
        temps.append(t)
        while temps[0] < t - a.fenetre - 2:
            temps.popleft()
            valeurs.popleft()

        duree = temps[-1] - temps[0]
        if duree >= a.fenetre and t - t_calc >= 1.0:
            t_calc = t
            lignes = estimer(temps, valeurs, a.fenetre, precedent)
            resultat = None
            if lignes is not None:
                for d, p in zip(lignes, juger(lignes, clf)):
                    d["proba"] = p
                    precedent[d["methode"]] = d["bpm_est"]
                    if journal:
                        journal.writerow([f"{t:.2f}", d["methode"], f"{d['bpm_est']:.1f}",
                                          f"{d['snr_db']:.2f}", f"{p:.2f}"])
                resultat = {d["methode"]: d for d in lignes}
                if a.sans_fenetre:
                    print(f"t = {t:5.1f} s | " + " | ".join(
                        f"{m} {resultat[m]['bpm_est']:5.1f} BPM p={resultat[m]['proba']:.2f}" for m in METHODES))

        if a.sans_fenetre:
            continue
        # Affichage
        if len(ips) > 1:
            texte(bgr, f"{(len(ips) - 1) / (ips[-1] - ips[0] + 1e-9):.0f} im/s", (a.largeur - 110, 30),
                  (200, 200, 200), 0.6, 1)
        if rois is None:
            texte(bgr, "Visage non detecte", (20, 40), (0, 0, 255))
        elif duree < a.fenetre:
            texte(bgr, f"Mesure en cours... {duree:.0f}/{a.fenetre:.0f} s (restez immobile)", (20, 40),
                  (255, 255, 255))
        if resultat:
            d = resultat[methode]
            fiable = d["proba"] >= 0.5
            coul = (0, 200, 0) if fiable else (0, 0, 255)
            texte(bgr, f"{methode} : {d['bpm_est']:.0f} BPM", (20, 85), coul, 1.2, 3)
            texte(bgr, f"{'FIABLE' if fiable else 'NON FIABLE'} (p = {d['proba']:.2f})", (20, 120), coul)
            y = 150
            for m in METHODES:
                if m != methode:
                    e = resultat[m]
                    texte(bgr, f"{m} {e['bpm_est']:.0f} BPM  p={e['proba']:.2f}", (20, y), (220, 220, 220), 0.55, 1)
                    y += 25
            dessiner_signal(bgr, d["signal"], coul)
        texte(bgr, "q : quitter   m : methode", (20, bgr.shape[0] - 125), (200, 200, 200), 0.5, 1)
        cv2.imshow("rPPG en direct", bgr)
        touche = cv2.waitKey(1) & 0xFF
        if touche == ord("q"):
            break
        if touche == ord("m"):
            methode = METHODES[(METHODES.index(methode) + 1) % len(METHODES)]

    cap.release()
    det.close()
    if fichier_csv:
        fichier_csv.close()
    if not a.sans_fenetre:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

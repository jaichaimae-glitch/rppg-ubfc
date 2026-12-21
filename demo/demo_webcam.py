# Démo live (Membre 3) : BPM en direct depuis la webcam, avec indicateur de fiabilité.
# Squelette à compléter :  python demo/demo_webcam.py --modele face_landmarker.task
import argparse
import collections
import time

import cv2
import numpy as np

from rppg.methodes import METHODE_FN, bpm_fft, signal_combine
from rppg.video import NOMS_ROI, creer_detecteur

FENETRE_SEC = 10.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--moteur", default="mediapipe", choices=["mediapipe", "haar"])
    ap.add_argument("--modele", default="face_landmarker.task")
    ap.add_argument("--methode", default="POS", choices=list(METHODE_FN))
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.camera)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    det = creer_detecteur(a.moteur, a.modele)
    tampon = collections.deque(maxlen=int(FENETRE_SEC * fps))
    bpm_txt, t_dernier = "--", 0.0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rois = det.roi(img)
        if rois is not None:
            ech = {}
            for nom, poly in rois.items():
                masque = np.zeros(img.shape[:2], np.uint8)
                cv2.fillConvexPoly(masque, poly, 255)
                ech[nom] = np.array([cv2.mean(img, mask=masque)[:3]])
                ech[f"npix_{nom}"] = np.array([np.count_nonzero(masque)])
                cv2.polylines(bgr, [poly], True, (0, 255, 0), 1)
            tampon.append(signal_combine(ech)[0])
        if len(tampon) == tampon.maxlen and time.time() - t_dernier > 1:
            bpm, snr = bpm_fft(METHODE_FN[a.methode](np.array(tampon), fps), fps)
            # TODO : remplacer ce seuil par classifieur_fiabilite.joblib (section 10 bis du notebook)
            bpm_txt = f"{bpm:.0f} BPM ({'fiable' if snr > 0 else 'peu fiable'})"
            t_dernier = time.time()
        cv2.putText(bgr, bpm_txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("rPPG live (q pour quitter)", bgr)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    det.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

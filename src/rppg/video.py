# video.py : partie « vidéo » du projet rPPG
# (détection du visage, ROI front + joues, dégradations simulées, extraction du signal RGB moyen)
# Utilisable depuis le notebook (import) ou en ligne de commande, dans un processus séparé :
#   python -m rppg.video extraire vid.avi sortie.npz --moteur mediapipe --modele face_landmarker.task
#   python -m rppg.video roi image.png sortie.json --moteur mediapipe --modele face_landmarker.task
import sys, json, argparse
import numpy as np
import cv2

# Indices des points du maillage MediaPipe pour chaque ROI (joues symétriques)
ROI_POINTS = {
    "front":  [107, 66, 69, 109, 10, 338, 299, 296, 336, 9],
    "joue_g": [116, 117, 118, 119, 100, 36, 205, 187, 123],
    "joue_d": [345, 346, 347, 348, 329, 266, 425, 411, 352],
}
NOMS_ROI = list(ROI_POINTS)


def degrader(img, condition, k, fps):
    # Applique la dégradation `condition` à l'image RGB `img` (image n°k), de façon reproductible
    if condition == "original":
        return img
    t = k / fps
    rng = np.random.default_rng(1000 + k)   # graine fixe par image
    if condition == "faible_lumiere":
        out = img.astype(np.float32) * 0.3 + rng.normal(0, 4, img.shape)
    elif condition == "variation_lumiere":
        gain = 1 + 0.25 * np.sin(2 * np.pi * 0.2 * t) + rng.uniform(-0.03, 0.03)
        out = img.astype(np.float32) * gain
    elif condition == "mouvement":
        h, w = img.shape[:2]
        tx = 15 * np.sin(2 * np.pi * 0.5 * t) + rng.normal(0, 2)
        ty = 8 * np.sin(2 * np.pi * 0.35 * t + 1) + rng.normal(0, 2)
        ang = 5 * np.sin(2 * np.pi * 0.3 * t)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        M[:, 2] += (tx, ty)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    else:
        raise ValueError(condition)
    return np.clip(out, 0, 255).astype(np.uint8)


def polygones_roi(points_px):
    # Enveloppe convexe des points de chaque ROI (points en pixels, tableau (478, 2))
    return {nom: cv2.convexHull(points_px[idx].astype(np.int32)) for nom, idx in ROI_POINTS.items()}


class DetecteurMP:
    # MediaPipe Face Landmarker en mode VIDEO (suivi temporel), sur CPU uniquement
    def __init__(self, modele):
        import mediapipe as mp                       # import ici : jamais chargé si on utilise Haar
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision
        self.mp = mp
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=modele,
                                              delegate=mp_tasks.BaseOptions.Delegate.CPU),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1, min_face_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.det = mp_vision.FaceLandmarker.create_from_options(options)
        self.ts = 0
        self.points = None

    def roi(self, img_rgb):
        self.ts += 33                                 # horodatage en ms, strictement croissant
        img = np.ascontiguousarray(img_rgb, dtype=np.uint8)
        res = self.det.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=img), self.ts)
        if not res.face_landmarks:
            return None
        h, w = img.shape[:2]
        self.points = np.array([[lm.x * w, lm.y * h] for lm in res.face_landmarks[0]], np.float32)
        return polygones_roi(self.points)

    def close(self):
        self.det.close()


class DetecteurHaar:
    # Repli : détecteur de Viola-Jones + ROI rectangulaires proportionnelles au cadre du visage,
    # avec lissage temporel du cadre pour limiter le tremblement
    def __init__(self, modele=None):
        self.casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.cadre = None
        self.points = None

    def roi(self, img_rgb):
        gris = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        faces = self.casc.detectMultiScale(gris, 1.1, 5, minSize=(80, 80))
        if len(faces):
            f = np.array(max(faces, key=lambda b: b[2] * b[3]), float)
            self.cadre = f if self.cadre is None else 0.8 * self.cadre + 0.2 * f
        if self.cadre is None:
            return None
        x, y, w, h = self.cadre
        def rect(x0, y0, x1, y1):
            return np.array([[x + x0 * w, y + y0 * h], [x + x1 * w, y + y0 * h],
                             [x + x1 * w, y + y1 * h], [x + x0 * w, y + y1 * h]], np.int32)
        return {"front": rect(0.30, 0.08, 0.70, 0.22), "joue_g": rect(0.15, 0.50, 0.35, 0.70),
                "joue_d": rect(0.65, 0.50, 0.85, 0.70)}

    def close(self):
        pass


def creer_detecteur(moteur, modele=None):
    return DetecteurMP(modele) if moteur == "mediapipe" else DetecteurHaar()


def extraire_rgb(chemin_avi, conditions, max_sec=None, moteur="mediapipe", modele=None):
    # Lit la vidéo une seule fois et renvoie, pour chaque condition, les moyennes RGB de chaque ROI
    cap = cv2.VideoCapture(chemin_avi)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_max = int(max_sec * fps) if max_sec else None
    detecteurs = {c: creer_detecteur(moteur, modele) for c in conditions}   # un détecteur par condition
    rgb = {c: {r: [] for r in NOMS_ROI} for c in conditions}
    npix = {c: {r: [] for r in NOMS_ROI} for c in conditions}
    temps = []   # horodatage réel de chaque image (s), lu dans le conteneur vidéo
    k = 0
    while True:
        ok, bgr = cap.read()
        if not ok or (n_max and k >= n_max):
            break
        temps.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        for c in conditions:
            im = degrader(img, c, k, fps)
            rois = detecteurs[c].roi(im)
            if rois is not None:
                for nom, poly in rois.items():
                    masque = np.zeros((h, w), np.uint8)
                    cv2.fillConvexPoly(masque, poly, 255)
                    rgb[c][nom].append(cv2.mean(im, mask=masque)[:3])
                    npix[c][nom].append(int(np.count_nonzero(masque)))
            else:   # visage perdu : valeur manquante (interpolée plus tard)
                for nom in NOMS_ROI:
                    rgb[c][nom].append((np.nan,) * 3)
                    npix[c][nom].append(0)
        k += 1
    cap.release()
    for d in detecteurs.values():
        d.close()
    sortie = {}
    for c in conditions:
        sortie[c] = {r: np.array(rgb[c][r], dtype=float) for r in NOMS_ROI}
        sortie[c].update({f"npix_{r}": np.array(npix[c][r]) for r in NOMS_ROI})
        sortie[c]["t"] = np.array(temps, dtype=float)
    return sortie, fps


def roi_image(chemin_img, moteur="mediapipe", modele=None):
    # ROI (et points du visage) sur une seule image, pour l'illustration
    img = cv2.cvtColor(cv2.imread(chemin_img), cv2.COLOR_BGR2RGB)
    det = creer_detecteur(moteur, modele)
    rois = det.roi(img)
    pts = det.points
    det.close()
    if rois is None:
        return None
    return {"rois": {k: v.reshape(-1, 2).tolist() for k, v in rois.items()},
            "points": None if pts is None else pts.tolist()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["extraire", "roi"])
    ap.add_argument("entree")
    ap.add_argument("sortie")
    ap.add_argument("--conditions", default="original")
    ap.add_argument("--max-sec", type=float, default=None)
    ap.add_argument("--moteur", default="mediapipe")
    ap.add_argument("--modele", default=None)
    a = ap.parse_args()
    if a.action == "extraire":
        brut, fps = extraire_rgb(a.entree, a.conditions.split(","), a.max_sec, a.moteur, a.modele)
        np.savez_compressed(a.sortie, brut=np.array(brut, dtype=object), fps=fps)
    else:
        with open(a.sortie, "w") as f:
            json.dump(roi_image(a.entree, a.moteur, a.modele), f)
    print("OK")
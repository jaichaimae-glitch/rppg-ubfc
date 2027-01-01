# Interface graphique de la démo : pouls (BPM) à partir d'une vidéo importée ou de la caméra.
#
#   python demo/interface.py            (ou double-clic sur Lancer_interface.bat sous Windows)
#
# Même chaîne que le notebook et que demo_webcam.py, dont les fonctions sont réutilisées :
#   visage -> ROI front + joues -> RGB moyen -> VERT / CHROM / POS -> FFT -> BPM -> fiabilité.
# Le calcul tourne dans un fil séparé ; la fenêtre Tkinter ne fait qu'afficher ce qu'il envoie.
import collections
import os
import queue
import sys
import threading
import time
import tkinter as tk
import urllib.request
from tkinter import filedialog, ttk

import cv2
import numpy as np

DOSSIER = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(DOSSIER)
sys.path.insert(0, DOSSIER)
from demo_webcam import (COULEURS_ROI, ECART_MAX, FS, INDICATEURS, METHODES, SNR_MIN, URL_MODELE,  # noqa: E402
                         charger_classifieur, estimer, juger, moyenne_rgb)
from rppg.methodes import METHODE_FN, bpm_fft, interpoler_nan, ratio_pics  # noqa: E402
from rppg.video import creer_detecteur  # noqa: E402

FENETRE, PAS = 10.0, 2.0     # fenêtre d'analyse et pas (s), comme dans le notebook
LARGEUR = 640                # largeur de traitement (px)
MODELE = os.path.join(RACINE, "face_landmarker.task")
CLASSIFIEUR = os.path.join(RACINE, "resultats", "classifieur_fiabilite.joblib")

FOND, CARTE, TEXTE, GRIS = "#f3f5f8", "#ffffff", "#1c2733", "#66727f"
VERT, ROUGE, BLEU, TRAIT = "#15803d", "#c62828", "#1f5fbf", "#d9dee5"
POLICE = "Segoe UI"


# ---------------------------------------------------------------- calcul (sans interface)

def charger_fiabilite():
    # Un fichier .joblib illisible (autre version de scikit-learn) ne doit pas bloquer la démo
    try:
        clf = charger_classifieur(CLASSIFIEUR)
        if clf:
            clf["modele"].set_params(n_jobs=1)       # plus rapide pour 3 lignes à la fois
            essai = dict.fromkeys(INDICATEURS, 1.0)
            juger([{**essai, "methode": m} for m in METHODES], clf)     # vérifie qu'il sait prédire
        return clf
    except Exception as e:
        print(f"Classifieur illisible ({e}) : règle simple utilisée à la place.")
        return None


def analyser_video(temps, valeurs, clf):
    # Résultat final d'une vidéo, comme la section 10 ter du notebook : filtrage sur toute la durée,
    # fenêtres de 10 s tous les 2 s, verdict de fiabilité pour chaque fenêtre et chaque méthode.
    t = np.asarray(temps, float) - temps[0]
    v = np.asarray(valeurs, float)
    absent = np.isnan(v[:, 0])
    if absent.mean() > 0.5:
        return None
    v = interpoler_nan(v)
    grille = np.arange(0, t[-1], 1 / FS)
    rgb = np.stack([np.interp(grille, t, v[:, c]) for c in range(3)], 1)
    absent = np.interp(grille, t, absent.astype(float)) > 0.5
    L, pas = int(FENETRE * FS), int(PAS * FS)
    if len(rgb) < L:
        return None
    signaux = {m: METHODE_FN[m](rgb, FS) for m in METHODES}
    lignes, precedent = [], {}
    for debut in range(0, len(rgb) - L + 1, pas):
        sl = slice(debut, debut + L)
        g = rgb[sl, 1]
        groupe = []
        for m in METHODES:
            s = signaux[m][sl]
            bpm, snr = bpm_fft(s, FS)
            groupe.append({"methode": m, "t": (debut + L) / FS, "bpm_est": bpm, "snr_db": snr,
                           "ratio_pics": ratio_pics(s, FS), "lum_moy": g.mean(),
                           "var_lum": g.std() / (g.mean() + 1e-9),
                           "pct_manquant": 100 * absent[sl].mean(), "signal": s,
                           "delta_bpm": abs(bpm - precedent.get(m, bpm))})
            precedent[m] = bpm
        med = np.median([d["bpm_est"] for d in groupe])
        for d in groupe:
            d["accord_methodes"] = abs(d["bpm_est"] - med)
        lignes += groupe
    for d, p in zip(lignes, juger(lignes, clf)):
        d["proba"] = float(p)
    return lignes


def resumer(lignes, methode):
    # (BPM médian, part de fenêtres fiables) ; médiane sur les fenêtres fiables s'il y en a
    d = [x for x in lignes if x["methode"] == methode]
    bons = [x["bpm_est"] for x in d if x["proba"] >= 0.5]
    return float(np.median(bons or [x["bpm_est"] for x in d])), len(bons) / len(d)


def raison(d, regle_simple):
    # Explique le verdict par les valeurs mesurées (le SNR compare le pouls au bruit)
    ecart = d["accord_methodes"]
    msg = f"SNR {d['snr_db']:.1f} dB, écart à la médiane des méthodes {ecart:.0f} BPM".replace(".", ",")
    if regle_simple and d["proba"] < 0.5:
        causes = (["signal trop bruité"] if d["snr_db"] <= SNR_MIN else []) + \
                 (["méthodes en désaccord"] if ecart >= ECART_MAX else [])
        msg += "\nCause : " + " et ".join(causes)
    return msg


def ouvrir_camera(numero):
    # Sous Windows, DirectShow ouvre la caméra bien plus vite que le pilote par défaut
    for pilote in ([cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]):
        cap = cv2.VideoCapture(numero, pilote)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap
        cap.release()
    return None


class Camera(threading.Thread):
    # Lit la caméra en continu et note l'heure d'ARRIVÉE de chaque image. Sans ce fil séparé, le calcul
    # du BPM (chaque seconde) retarde la lecture, fausse les horodatages et ajoute du bruit au signal.
    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap, self.images = cap, collections.deque(maxlen=60)
        self.actif, self.t, self.t0 = True, 0.0, time.perf_counter()
        self.start()

    def run(self):
        while self.actif:
            ok, img = self.cap.read()
            if not ok:
                break
            self.images.append((time.perf_counter() - self.t0, img))
        self.actif = False

    def read(self):
        while not self.images:
            if not self.is_alive():
                return False, None
            time.sleep(0.002)
        self.t, img = self.images.popleft()
        return True, img

    def fermer(self):
        self.actif = False
        self.join(3)


class Mesure(threading.Thread):
    # Lit la source (numéro de caméra ou chemin de vidéo) et envoie images et résultats à l'interface
    def __init__(self, source, clf):
        super().__init__(daemon=True)
        self.source, self.clf = source, clf
        self.camera = isinstance(source, int)
        self.arret = threading.Event()
        self.messages = queue.Queue()
        self.image = None                 # dernière image seulement : l'affichage peut en sauter

    def dire(self, genre, valeur=None):
        self.messages.put((genre, valeur))

    def run(self):
        cap = det = flux = None
        try:
            self.dire("etat", "Ouverture de la caméra…" if self.camera else "Ouverture de la vidéo…")
            cap = ouvrir_camera(self.source) if self.camera else cv2.VideoCapture(self.source)
            if cap is None or not cap.isOpened():
                self.dire("erreur", "Caméra introuvable ou déjà utilisée par une autre application."
                          if self.camera else "Impossible de lire cette vidéo.")
                return
            self.dire("etat", "Chargement de la détection du visage…")
            det = self.detecteur()
            flux = Camera(cap) if self.camera else cap
            self.boucle(flux, det, cap.get(cv2.CAP_PROP_FPS) or 30.0)
        except Exception as e:
            self.dire("erreur", f"Erreur pendant la mesure : {e}")
        finally:
            if self.camera and flux is not None:
                flux.fermer()
            if cap is not None:
                cap.release()
            if det is not None:
                det.close()
            self.dire("fin")

    def detecteur(self):
        try:
            if not os.path.exists(MODELE):
                partiel = MODELE + ".part"
                urllib.request.urlretrieve(URL_MODELE, partiel)
                os.replace(partiel, MODELE)
            det = creer_detecteur("mediapipe", MODELE)
            self.dire("moteur", "MediaPipe")
            return det
        except Exception as e:            # pas d'Internet ou MediaPipe absent : détecteur d'OpenCV
            print(f"MediaPipe indisponible ({e}) : détecteur de Haar à la place.")
            self.dire("moteur", "Haar (repli)")
            return creer_detecteur("haar")

    def boucle(self, cap, det, fps):
        total = 0 if self.camera else cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        temps, valeurs, precedent = [], [], {}
        t_calc = -1.0
        while not self.arret.is_set():
            ok, bgr = cap.read()
            if not ok:
                if self.camera:
                    self.dire("erreur", "La caméra n'envoie plus d'images.")
                break
            # Heure d'arrivée de l'image pour la caméra, horodatage du fichier pour une vidéo
            t = cap.t if self.camera else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if temps and t <= temps[-1]:
                t = temps[-1] + 1 / fps
            if bgr.shape[1] != LARGEUR:
                bgr = cv2.resize(bgr, (LARGEUR, int(bgr.shape[0] * LARGEUR / bgr.shape[1])),
                                 interpolation=cv2.INTER_AREA)
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rois = det.roi(img)
            valeurs.append(moyenne_rgb(img, rois) if rois is not None else np.full(3, np.nan))
            temps.append(t)
            if self.camera:               # en direct, on ne garde que la fenêtre utile
                while temps[0] < t - FENETRE - 2:
                    del temps[0], valeurs[0]
            for nom, poly in (rois or {}).items():
                b, v, r = COULEURS_ROI[nom]
                cv2.polylines(img, [poly], True, (r, v, b), 2)
            self.image = img[:, ::-1] if self.camera else img      # effet miroir pour la caméra
            duree = t - temps[0]
            ips = (len(temps) - 1) / duree if duree > 0 else 0
            self.dire("avance", (duree, total, t, rois is not None, ips))
            if duree >= FENETRE and t - t_calc >= 1.0:
                t_calc = t
                lignes = estimer(temps, valeurs, FENETRE, precedent)
                if lignes:
                    for d, p in zip(lignes, juger(lignes, self.clf)):
                        d["proba"], d["t"] = float(p), t
                        precedent[d["methode"]] = d["bpm_est"]
                self.dire("mesure", lignes)
        if self.camera or self.arret.is_set():
            return
        if not temps or temps[-1] - temps[0] < FENETRE:
            self.dire("erreur", "Vidéo trop courte : il faut au moins 10 s (30 s conseillées).")
            return
        lignes = analyser_video(temps, valeurs, self.clf)
        if lignes:
            self.dire("bilan", lignes)
        else:
            self.dire("erreur", "Visage absent sur plus de la moitié de la vidéo : mesure impossible.")


# ---------------------------------------------------------------- interface

class Interface:
    def __init__(self, racine):
        self.racine = racine
        self.clf = charger_fiabilite()
        self.mesure = None
        self.lignes, self.bilan = [], False
        self.photo = None
        self.methode = tk.StringVar(value="POS")
        self.num_camera = tk.StringVar(value="0")
        self.construire()
        self.vider()
        racine.protocol("WM_DELETE_WINDOW", self.quitter)
        self.rafraichir()

    def construire(self):
        r = self.racine
        r.title("Mesure du pouls par vidéo (rPPG)")
        r.configure(bg=FOND)
        r.geometry(f"{min(1180, r.winfo_screenwidth() - 40)}x{min(700, r.winfo_screenheight() - 100)}")
        r.minsize(900, 560)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", font=(POLICE, 12), padding=(14, 8), background=CARTE, foreground=TEXTE)
        style.configure("P.TButton", font=(POLICE, 12, "bold"), background=BLEU, foreground="white")
        style.map("P.TButton", background=[("disabled", "#aab6c5"), ("active", "#184c99")],
                  foreground=[("disabled", "white")])
        style.configure("TRadiobutton", font=(POLICE, 11), background=FOND, foreground=TEXTE)
        style.configure("TLabel", font=(POLICE, 11), background=FOND, foreground=TEXTE)
        style.configure("TProgressbar", background=BLEU, troughcolor=TRAIT, borderwidth=0)

        barre = tk.Frame(r, bg=FOND)
        barre.pack(fill="x", padx=18, pady=(16, 10))
        self.b_video = ttk.Button(barre, text="Importer une vidéo", style="P.TButton", command=self.importer)
        self.b_cam = ttk.Button(barre, text="Lancer la caméra", style="P.TButton", command=self.lancer_camera)
        self.b_stop = ttk.Button(barre, text="Arrêter", command=self.arreter)
        for b in (self.b_video, self.b_cam, self.b_stop):
            b.pack(side="left", padx=(0, 10))
        ttk.Label(barre, text="Caméra n°").pack(side="left", padx=(6, 4))
        ttk.Spinbox(barre, from_=0, to=5, width=2, textvariable=self.num_camera, state="readonly",
                    font=(POLICE, 11)).pack(side="left")
        for m in reversed(METHODES):
            ttk.Radiobutton(barre, text=m, value=m, variable=self.methode,
                            command=self.afficher).pack(side="right", padx=(8, 0))
        ttk.Label(barre, text="Méthode :").pack(side="right")

        bas = tk.Frame(r, bg=FOND)
        bas.pack(side="bottom", fill="x", padx=18, pady=(6, 12))
        self.progres = ttk.Progressbar(bas, maximum=100)
        self.progres.pack(fill="x")
        self.etat = ttk.Label(bas, text="")
        self.etat.pack(side="left", pady=(6, 0))
        self.moteur = ttk.Label(bas, foreground=GRIS, font=(POLICE, 10))
        self.moteur.pack(side="right", pady=(6, 0))

        corps = tk.Frame(r, bg=FOND)
        corps.pack(fill="both", expand=True, padx=18)
        corps.columnconfigure(0, weight=3, uniform="c")
        corps.columnconfigure(1, weight=2, uniform="c")
        corps.rowconfigure(0, weight=1)
        self.ecran = tk.Canvas(corps, bg="#10161d", highlightthickness=0)
        self.ecran.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        droite = tk.Frame(corps, bg=CARTE, highlightbackground=TRAIT, highlightthickness=1)
        droite.grid(row=0, column=1, sticky="nsew")
        self.l_titre = tk.Label(droite, bg=CARTE, fg=GRIS, font=(POLICE, 12), anchor="w")
        self.l_titre.pack(fill="x", padx=18, pady=(12, 0))
        self.l_bpm = tk.Label(droite, bg=CARTE, fg=TEXTE, font=(POLICE, 46, "bold"), anchor="w")
        self.l_bpm.pack(fill="x", padx=16)
        self.l_verdict = tk.Label(droite, bg=CARTE, font=(POLICE, 13, "bold"), anchor="w")
        self.l_verdict.pack(fill="x", padx=18)
        self.l_autres = tk.Label(droite, bg=CARTE, fg=GRIS, font=(POLICE, 11), anchor="w", justify="left")
        self.l_autres.pack(fill="x", padx=18, pady=(4, 8))
        self.g_signal = self.graphe(droite, "Signal du pouls (5 dernières secondes)")
        self.g_bpm = self.graphe(droite, "BPM au cours du temps (plein : fiable, vide : non fiable)")
        for c in (self.ecran, self.g_signal, self.g_bpm):
            c.bind("<Configure>", lambda e: self.afficher())

    def graphe(self, parent, titre):
        tk.Label(parent, text=titre, bg=CARTE, fg=GRIS, font=(POLICE, 10), anchor="w").pack(fill="x", padx=18)
        c = tk.Canvas(parent, bg=CARTE, height=60, highlightthickness=0)
        c.pack(fill="both", expand=True, padx=14, pady=(2, 8))
        return c

    # --- actions

    def importer(self):
        chemin = filedialog.askopenfilename(
            parent=self.racine, title="Choisir une vidéo du visage",
            filetypes=[("Vidéos", "*.mp4 *.mov *.avi *.mkv *.webm *.m4v *.3gp"), ("Tous les fichiers", "*.*")])
        if chemin:
            self.demarrer(chemin)

    def lancer_camera(self):
        self.demarrer(int(self.num_camera.get()))

    def demarrer(self, source):
        if self.mesure:                   # une seule mesure à la fois
            return
        self.vider()
        self.mesure = Mesure(source, self.clf)
        self.mesure.start()
        self.boutons()

    def arreter(self):
        if self.mesure:
            self.mesure.arret.set()
            self.etat["text"] = "Arrêt…"

    def quitter(self):
        if self.mesure:
            self.mesure.arret.set()
            self.mesure.join(3)           # laisse le temps de libérer la caméra
        self.racine.destroy()

    def boutons(self):
        libre = "disabled" if self.mesure else "normal"
        self.b_video["state"] = self.b_cam["state"] = libre
        self.b_stop["state"] = "normal" if self.mesure else "disabled"

    def vider(self):
        self.lignes, self.bilan, self.photo, self.echec = [], False, None, False
        self.progres["value"] = 0
        self.etat.configure(text="Prêt. Visage de face, bien éclairé, sans bouger ni parler.", foreground=TEXTE)
        self.moteur["text"] = "Fiabilité : " + ("forêt aléatoire" if self.clf else "règle simple (SNR + accord)")
        self.boutons()
        self.afficher()

    # --- affichage

    def rafraichir(self):
        m = self.mesure
        if m:
            image, m.image = m.image, None
            if image is not None:
                self.montrer(image)
            while self.mesure:
                try:
                    genre, valeur = m.messages.get_nowait()
                except queue.Empty:
                    break
                self.recevoir(m, genre, valeur)
        self.racine.after(20, self.rafraichir)

    def recevoir(self, m, genre, valeur):
        if genre == "etat":
            self.etat["text"] = valeur
        elif genre == "moteur":
            self.moteur["text"] = f"Visage : {valeur}   |   {self.moteur['text']}"
        elif genre == "avance" and not m.arret.is_set():
            duree, total, t, visage, ips = valeur
            if not visage:
                msg = "Visage non détecté : placez-vous face à la caméra."
            elif not m.camera:
                msg = f"Analyse de la vidéo : {t:.0f} s" + (f" sur {total:.0f} s" if total else "")
            elif duree < FENETRE:
                msg = f"Mesure en cours : {duree:.0f} s sur {FENETRE:.0f} s, restez immobile."
            else:
                msg = f"Mesure en direct, mise à jour chaque seconde ({ips:.0f} images/s)."
            self.etat["text"] = msg
            self.progres["value"] = (100 * min(1, duree / FENETRE) if m.camera
                                     else 100 * min(1, t / total) if total else 0)
        elif genre == "mesure":
            # None : visage perdu trop longtemps, on n'affiche plus l'ancien BPM comme s'il était actuel
            self.lignes = (self.lignes + valeur)[-180:] if valeur else []
            self.afficher()
        elif genre == "bilan":
            self.lignes, self.bilan = valeur, True
            self.progres["value"] = 100
            self.afficher()
        elif genre == "erreur":
            self.echec = True
            self.etat.configure(text=valeur, foreground=ROUGE)
        elif genre == "fin":
            self.mesure = None
            self.boutons()
            if not self.echec:
                self.etat["text"] = "Analyse terminée." if self.bilan else "Mesure arrêtée."

    def montrer(self, img):
        L, H = max(self.ecran.winfo_width(), 50), max(self.ecran.winfo_height(), 50)
        h, w = img.shape[:2]
        e = min(L / w, H / h)
        img = cv2.resize(img, (max(1, int(w * e)), max(1, int(h * e))))
        h, w = img.shape[:2]
        self.photo = tk.PhotoImage(data=b"P6 %d %d 255\n" % (w, h) + img.tobytes(), format="PPM")
        self.ecran.delete("all")
        self.ecran.create_image(L // 2, H // 2, image=self.photo)

    def afficher(self):
        m = self.methode.get()
        if self.photo is None:
            self.ecran.delete("all")
            self.ecran.create_text(self.ecran.winfo_width() // 2, self.ecran.winfo_height() // 2, fill="#aab6c5",
                                   font=(POLICE, 14), justify="center", width=self.ecran.winfo_width() - 40,
                                   text="Importez une vidéo de votre visage\nou lancez la caméra")
        self.g_signal.delete("all")
        self.g_bpm.delete("all")
        miennes = [d for d in self.lignes if d["methode"] == m]
        if not miennes:
            self.l_titre["text"] = "Fréquence cardiaque"
            self.l_bpm.configure(text="-- BPM", fg=TEXTE)
            self.l_verdict["text"] = self.l_autres["text"] = ""
            return
        d = miennes[-1]
        if self.bilan:
            bpm, part = resumer(self.lignes, m)
            fiable = part >= 0.5
            self.l_titre["text"] = f"Résultat sur toute la vidéo ({m})"
            verdict = f"{'FIABLE' if fiable else 'NON FIABLE'} : {100 * part:.0f} % des fenêtres jugées fiables"
            autres = [(a, resumer(self.lignes, a)[0]) for a in METHODES if a != m]
        else:
            bpm, fiable = d["bpm_est"], d["proba"] >= 0.5
            self.l_titre["text"] = f"Fréquence cardiaque ({m})"
            verdict = "FIABLE" if fiable else "NON FIABLE"
            if self.clf:
                verdict += f" (probabilité {100 * d['proba']:.0f} %)"
            autres = [(x["methode"], x["bpm_est"]) for x in self.lignes[-len(METHODES):] if x["methode"] != m]
        coul = VERT if fiable else ROUGE
        self.l_bpm.configure(text=f"{bpm:.0f} BPM", fg=coul)
        self.l_verdict.configure(text=verdict, fg=coul)
        self.l_autres["text"] = "     ".join(f"{a} : {b:.0f} BPM" for a, b in autres)
        if not self.bilan:
            self.l_autres["text"] += "\n" + raison(d, self.clf is None)
        self.tracer_signal(d["signal"], coul)
        self.tracer_bpm(miennes)

    def tracer_signal(self, s, coul):
        c = self.g_signal
        w, h = c.winfo_width(), c.winfo_height()
        s = s[-int(5 * FS):]
        s = np.clip((s - s.mean()) / (s.std() + 1e-9), -2.5, 2.5)
        x, y = np.linspace(4, w - 4, len(s)), h / 2 - s * (h / 2 - 4) / 2.5
        c.create_line(*np.stack([x, y], 1).ravel().tolist(), fill=coul, width=2)

    def tracer_bpm(self, d):
        c = self.g_bpm
        w, h = c.winfo_width(), c.winfo_height()
        t, b = np.array([x["t"] for x in d]), np.array([x["bpm_est"] for x in d])
        bas, haut = 10 * np.floor(b.min() / 10) - 10, 10 * np.ceil(b.max() / 10) + 10
        etendue = max(t[-1] - t[0], 10)
        X = 38 + (t - t[0]) / etendue * (w - 50)
        Y = 8 + (haut - b) / (haut - bas) * (h - 34)
        for v in (bas, (bas + haut) / 2, haut):
            y = 8 + (haut - v) / (haut - bas) * (h - 34)
            c.create_line(38, y, w - 8, y, fill=TRAIT)
            c.create_text(32, y, text=f"{v:.0f}", anchor="e", fill=GRIS, font=(POLICE, 9))
        if len(d) > 1:
            c.create_line(*np.stack([X, Y], 1).ravel().tolist(), fill="#9db4d6", width=2)
        for x, y, e in zip(X, Y, d):
            c.create_oval(x - 4, y - 4, x + 4, y + 4, outline=BLEU, width=2,
                          fill=BLEU if e["proba"] >= 0.5 else CARTE)
        c.create_text(38, h - 8, text=f"{t[0]:.0f} s", anchor="w", fill=GRIS, font=(POLICE, 9))
        if len(d) > 1:
            c.create_text(w - 8, h - 8, text=f"{t[0] + etendue:.0f} s", anchor="e", fill=GRIS, font=(POLICE, 9))


def main():
    racine = tk.Tk()
    Interface(racine)
    racine.mainloop()


if __name__ == "__main__":
    main()

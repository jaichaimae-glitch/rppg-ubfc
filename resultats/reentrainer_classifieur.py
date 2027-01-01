import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

SEUIL_FIABLE = 5.0
INDICATEURS = ["snr_db", "ratio_pics", "accord_methodes", "delta_bpm", "lum_moy", "var_lum", "pct_manquant"]

RES = pd.read_csv(sys.argv[1])
X = pd.concat([RES[INDICATEURS], pd.get_dummies(RES["methode"], prefix="methode", dtype=float)], axis=1)
X["ratio_pics"] = np.log10(X["ratio_pics"])
y = (RES["erreur_abs"] < SEUIL_FIABLE).astype(int)
cols = list(X.columns)
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                            random_state=0, n_jobs=-1).fit(X[cols], y)
joblib.dump({"modele": rf, "colonnes": cols, "seuil_bpm": SEUIL_FIABLE}, sys.argv[2])
print(f"{len(y)} fenetres, {100 * y.mean():.1f} % fiables -> modele enregistre : {sys.argv[2]}")

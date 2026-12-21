# Résultats

Le notebook écrit ses sorties dans `RPPG_WORK_DIR/resultats/` (par défaut `/content/rppg/resultats` sous Colab) :

| Fichier | Contenu |
|---|---|
| `resultats_fenetres.csv` | une ligne par fenêtre de 10 s × méthode × condition (BPM estimé, référence, erreur, `snr_db`…) |
| `evaluation_original.png` | BPM estimé vs référence + Bland-Altman (section 9) |
| `robustesse_conditions.png` | MAE et SNR par condition (section 10) |
| `classifieur_roc.png` | ROC + matrice de confusion du classifieur de fiabilité (section 10 bis) |
| `classifieur_fiabilite.joblib` | modèle utilisé par la démo live |

Copier dans `resultats/figures/` (et `rapport/figures/`) les figures retenues pour le rapport.
Les CSV et le modèle ne sont pas versionnés (`.gitignore`).

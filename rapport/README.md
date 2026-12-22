# Rapport et présentation LaTeX (projet rPPG)

Compilation (deux passes pour la table des matières) :

    pdflatex rapport.tex && pdflatex rapport.tex
    pdflatex presentation.tex && pdflatex presentation.tex

Ou sur Overleaf : importer tout le dossier (zip), compilateur pdfLaTeX.

`commun.tex` contient le schéma de la chaîne et le graphique de MAE (partagés).

## Figures à ajouter depuis le notebook (dossier `figures/`)

Tant qu'un fichier manque, un cadre indique son nom à la place de la figure.
Dès qu'il est copié dans `figures/` avec ce nom exact, il apparaît automatiquement.

| Fichier                     | Où le trouver dans le notebook                                     |
|-----------------------------|--------------------------------------------------------------------|
| `evaluation_original.png`   | enregistré par la section 9 dans `/content/rppg/resultats/`         |
| `robustesse_conditions.png` | enregistré par la section 10 dans `/content/rppg/resultats/`        |
| `classifieur_roc.png`       | enregistré par la section 10 bis dans `/content/rppg/resultats/`    |
| `roi_illustration.png`      | image de la cellule « Illustration : ROI » (section 5), clic droit → enregistrer |
| `conditions_apercu.png`     | image de la cellule « Aperçu des conditions » (section 6)          |
| `webcam_direct.png`         | capture d'écran de la mesure en direct (section 10 quater ou demo_webcam.py) |

`video_perso_bpm.png` (vidéo personnelle, section 10 ter) est déjà inclus.
Après l'essai avec une vraie webcam, compléter aussi l'encadré orange de la section 4.6 du rapport.

Toutes les valeurs des tableaux viennent des sorties enregistrées du notebook exécuté dans Colab (8 sujets).
Les figures ont été capturées à partir de ces mêmes sorties, en taille réelle.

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

Les valeurs non disponibles dans le dernier résumé du run Colab (RMSE, % < 5 BPM de VERT/CHROM,
exactitude équilibrée des modèles logistiques) sont marquées « -- » dans les tableaux du rapport :
les compléter à partir des tableaux `tab_methodes` et `tab_clf` du notebook.

# Travailler à trois sur le dépôt

## Branches

- `main` : toujours une version qui tourne (notebook exécutable, rapport qui compile).
- Une branche par tâche : `video/suivi-roi`, `donnees/degradations`, `signal/classifieur`, `rapport/discussion`…
- On fusionne dans `main` par *pull request*, relue par un autre membre.

```bash
git checkout main && git pull
git checkout -b signal/classifieur
# ... modifications ...
git add -A && git commit -m "Classifieur : ajout de la forêt aléatoire"
git push -u origin signal/classifieur      # puis ouvrir la pull request sur GitHub
```

## Notebook

- Un seul notebook livrable : `notebooks/rPPG_UBFC_JAI_Chaimae.ipynb` (coordonné par le Membre 1).
- Avant de committer : *Modifier → Effacer toutes les sorties* sauf pour la version finale,
  pour garder des diffs lisibles et un fichier léger.
- Le code stable passe dans `src/rppg/` ; le notebook l'appelle ou le recopie avec commentaires.

## Données et résultats

- Jamais de vidéo, de `.npz` ou de modèle `.joblib` dans git (`.gitignore` s'en charge).
- Figures retenues pour le rapport : `resultats/figures/` et `rapport/figures/` (même nom de fichier
  que celui attendu par `\figextern`, voir `rapport/README.md`).

## Avant chaque pull request

- `pytest` passe.
- Le rapport compile (`pdflatex rapport.tex` deux fois, ou Overleaf).

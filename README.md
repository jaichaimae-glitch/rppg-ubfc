# Estimation du rythme cardiaque sans contact par vidéo (rPPG)

Projet du module **Traitement vidéo** (Master IT, S3), sous la direction de **Pr Soufiana Mekouar**.

On mesure le pouls à partir d'une simple vidéo du visage : à chaque battement, la couleur de la peau
varie très légèrement (surtout dans le canal vert). On extrait ce signal, on le filtre, puis on estime
le BPM et on le compare à un oxymètre de pouls, en conditions normales puis dégradées (lumière, mouvement).

**Groupe :** JAI Chaimae, Bouadou Hasnaa, Matal El Mahdi
**Données :** [UBFC-rPPG](data/README.md) DATASET_2 (sous-échantillon de 8 sujets)

## Chaîne de traitement

```
vidéo ──► visage (MediaPipe Face Landmarker / Haar) ──► ROI front + joues ──► RGB moyen
      ──► passe-bande 0,7–4 Hz ──► VERT / CHROM / POS ──► FFT ──► BPM + SNR
      ──► évaluation vs oxymètre (MAE, RMSE, Pearson) ──► classifieur de fiabilité
```

## Structure du dépôt

```
.
├── notebooks/
│   └── rPPG_UBFC.ipynb   # notebook commenté (livrable), prévu pour Google Colab
├── src/rppg/                         # code réutilisable extrait du notebook
│   ├── donnees.py                    # sujets UBFC, vérité terrain, infos vidéo
│   ├── video.py                      # visage, ROI, dégradations simulées, extraction RGB (CLI)
│   └── methodes.py                   # filtre, VERT / CHROM / POS, BPM par FFT, SNR
├── demo/
│   ├── interface.py                  # interface graphique : vidéo importée ou caméra
│   └── demo_webcam.py                # démo en direct : BPM depuis la webcam + verdict du classifieur
├── Lancer_interface.bat              # ouvre l'interface par double-clic (Windows)
├── tests/                            # tests sur signal synthétique (pytest)
├── data/                             # dataset UBFC (non versionné, voir data/README.md)
├── resultats/                        # CSV et figures générés (seules les figures retenues sont versionnées)
├── rapport/                          # rapport + présentation LaTeX (Overleaf / pdflatex)
│   ├── rapport.tex  presentation.tex  commun.tex
│   └── figures/
└── docs/                             # architecture, présentation au groupe, sujets du module
```

## Démarrage rapide

**Google Colab (recommandé)** : ouvrir `notebooks/rPPG_UBFC.ipynb`, régler `DATA_DIR`
(section 3), puis *Exécution → Tout exécuter*. La première cellule installe OpenCV 4.12 + MediaPipe
et redémarre la session une fois.

**En local :**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest                                   # vérifie les méthodes sur un signal synthétique

# extraction RGB d'une vidéo en ligne de commande
python -m rppg.video extraire data/DATASET_2/subject1/vid.avi subject1.npz \
       --conditions original,mouvement --moteur haar
```

> ⚠️ OpenCV 5.x plante sur les `vid.avi` brutes d'UBFC : garder **une seule** version,
> `opencv-contrib-python` 4.12.

## Interface graphique

Double-cliquer sur `Lancer_interface.bat` (Windows) ou lancer `python demo/interface.py`, puis :

- **Importer une vidéo** : choisir une vidéo du visage (10 s minimum, 30 s conseillées). Le résultat final
  est le BPM médian des fenêtres de 10 s jugées fiables, calculé comme dans la section 10 ter du notebook.
- **Lancer la caméra** : le BPM s'affiche après 10 s puis se met à jour chaque seconde.

Le choix VERT / CHROM / POS se change à tout moment, même après l'analyse. Pour utiliser la forêt aléatoire,
placer `classifieur_fiabilite.joblib` dans `resultats/` (étape 1 ci-dessous) ; sinon une règle simple
la remplace. Le mode utilisé est écrit en bas à droite.

## Démo en direct (webcam)

Deux possibilités :

- **Dans Colab** : section 10 quater du notebook. La caméra passe par le navigateur (cliquer sur
  *Autoriser*), le BPM s'affiche sous la vidéo et se met à jour chaque seconde.
- **Sur le PC** (plus fluide) : le script ci-dessous, dans le même environnement que plus haut
  (`opencv-contrib-python` 4.12 *non headless*, pour l'affichage).

1. Exécuter le notebook sur Colab jusqu'à la section 10 bis, puis télécharger
   `/content/rppg/resultats/classifieur_fiabilite.joblib` (panneau Fichiers à gauche, clic droit → Télécharger)
   et le placer dans `resultats/` du dépôt.
2. Lancer :

```bash
python demo/demo_webcam.py                        # webcam 0, méthode POS
python demo/demo_webcam.py --source 1             # autre webcam
python demo/demo_webcam.py --csv mesures.csv      # garde chaque estimation (pour le rapport)
python demo/demo_webcam.py --source video.mp4     # rejoue une vidéo enregistrée
```

Le modèle MediaPipe (`face_landmarker.task`, 4 Mo) est téléchargé au premier lancement. Après 10 s
d'immobilité, le BPM s'affiche et se met à jour chaque seconde : en **vert** si le classifieur juge la
mesure fiable, en **rouge** sinon (sans le fichier `.joblib`, une règle simple SNR + accord des méthodes
est utilisée). Touche `m` : changer de méthode (VERT / CHROM / POS), `q` : quitter.
Le temps de chaque image est mesuré (horloge réelle), car la fréquence d'une webcam varie avec la lumière.

Conseils : visage bien éclairé de face, sans contre-jour ni néon, ne pas bouger ni parler.


## Premiers résultats (8 sujets, MAE en BPM)

| Condition          | VERT | CHROM | POS  |
|--------------------|-----:|------:|-----:|
| Originale          | 10,2 | 1,80  | 1,69 |
| Faible lumière     |  –   |  –    | 7,37 |
| Variation lumière  | 50,6 | 38,3  | 1,68 |
| Mouvement          | 29,9 | 1,76  | 1,78 |

Classifieur de fiabilité (fiable = erreur < 5 BPM, validation par sujet laissé de côté) :
AUC 0,86 avec le SNR seul, 0,96 en régression logistique et forêt aléatoire. Garder les fenêtres
jugées fiables fait passer la MAE globale de 13,9 à 2,55 BPM (71,5 % des fenêtres conservées).

## Répartition du travail

| Rôle | Périmètre | Dossiers |
|---|---|---|
| **Membre 1** | vidéo : visage, ROI, suivi, signal RGB ; coordination du notebook | `src/rppg/video.py`, `notebooks/` |
| **Membre 2** | données UBFC, dégradations, rPPG-Toolbox, évaluation | `src/rppg/donnees.py`, `data/`, `resultats/` |
| **Membre 3** | signal : VERT / CHROM / POS / BPM, classifieur de fiabilité, démo live | `src/rppg/methodes.py`, `demo/` |
| **Tous** | rapport et présentation | `rapport/` |

Voir [CONTRIBUTING.md](CONTRIBUTING.md) pour la façon de travailler à trois sur le dépôt.

## Échéances

- Rapport + notebook : **06 janvier 2027**
- Présentation : date à confirmer

## Références

- G. de Haan, V. Jeanne, *Robust pulse rate from chrominance-based rPPG*, IEEE TBME, 2013 (CHROM)
- W. Wang et al., *Algorithmic principles of remote PPG*, IEEE TBME, 2017 (POS)
- S. Bobbia et al., *Unsupervised skin tissue segmentation for remote photoplethysmography*, PRL, 2019 (UBFC-rPPG)
- X. Liu et al., *rPPG-Toolbox: Deep Remote PPG Toolbox*, NeurIPS 2023

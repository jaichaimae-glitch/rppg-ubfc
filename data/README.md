# Données : UBFC-rPPG DATASET_2

Les vidéos ne sont **pas** dans le dépôt (trop lourdes, et licence des auteurs).

1. Demander/télécharger le dataset sur la page officielle d'UBFC-rPPG (DATASET_2).
   Dossier Drive public utilisé par le groupe : https://drive.google.com/drive/folders/1o0XU4gTIo46YfwaWjIgbtCncc-oF44Xk
2. Sous Colab (recommandé) : ajouter un raccourci du dossier dans « Mon Drive » puis régler `DATA_DIR`
   dans la cellule de configuration du notebook (section 3).
3. En local : placer les sujets ici, ou pointer `RPPG_DATA_DIR` vers leur dossier.

Structure attendue :

```
data/DATASET_2/
├── subject1/
│   ├── vid.avi
│   └── ground_truth.txt   # ligne 1 = PPG, ligne 2 = BPM oxymètre, ligne 3 = temps
├── subject3/
└── ...
```

Sous-échantillon utilisé : 8 sujets (1, 3, 4, 5, 8, 9, 10, 11). subject11 contient des BPM aberrants
(1 BPM) : ils sont filtrés (40–180 BPM) par `rppg.donnees.lire_verite_terrain`.

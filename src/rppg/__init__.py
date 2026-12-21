"""rppg : estimation du rythme cardiaque sans contact par vidéo (projet UBFC-rPPG).

Modules
-------
- donnees  : lecture du dataset UBFC-rPPG (sujets, vérité terrain, infos vidéo)
- video    : détection du visage, ROI front + joues, dégradations, extraction RGB  (Membre 1)
- methodes : filtrage, méthodes VERT / CHROM / POS, BPM par FFT, SNR                (Membre 3)
"""
__version__ = "0.1.0"

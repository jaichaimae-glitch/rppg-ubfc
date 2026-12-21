# methodes.py : traitement du signal rPPG (repris du notebook, sections 7 et 8)
import numpy as np
from scipy import signal

F_MIN, F_MAX = 0.7, 4.0                      # bande cardiaque en Hz (42 à 240 BPM)
NOMS_ROI = ["front", "joue_g", "joue_d"]


def interpoler_nan(x):
    """Interpolation linéaire des images où le visage n'a pas été trouvé (x : (T, C))."""
    x = x.copy()
    for j in range(x.shape[1]):
        v = x[:, j]
        bad = np.isnan(v)
        if bad.all():
            v[:] = 0
        elif bad.any():
            v[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), v[~bad])
    return x


def signal_combine(d):
    """Moyenne des ROI pondérée par leur nombre de pixels -> signal RGB (T, 3)."""
    poids = np.stack([d[f"npix_{r}"] for r in NOMS_ROI], 1).astype(float)
    vals = np.stack([d[r] for r in NOMS_ROI], 1)
    poids[np.isnan(vals[..., 0])] = 0
    tot = poids.sum(1, keepdims=True)
    comb = np.where(tot > 0, np.nansum(vals * poids[..., None], 1) / np.maximum(tot, 1), np.nan)
    return interpoler_nan(comb)


def passe_bande(x, fs, fmin=F_MIN, fmax=F_MAX, ordre=3):
    b, a = signal.butter(ordre, [fmin / (fs / 2), fmax / (fs / 2)], btype="bandpass")
    return signal.filtfilt(b, a, x, axis=0)


def rppg_vert(rgb, fs):
    g = rgb[:, 1] / np.mean(rgb[:, 1]) - 1
    return passe_bande(g, fs)


def rppg_chrom(rgb, fs, win_sec=1.6):
    """CHROM (de Haan & Jeanne, 2013), alpha sur fenêtres glissantes + recouvrement-addition."""
    n = len(rgb)
    L = int(round(win_sec * fs))
    L += L % 2
    pas = L // 2
    sortie = np.zeros(n)
    hann = signal.windows.hann(L)
    for debut in range(0, n - L + 1, pas):
        seg = rgb[debut:debut + L]
        rn = seg / seg.mean(0)
        X = 3 * rn[:, 0] - 2 * rn[:, 1]
        Y = 1.5 * rn[:, 0] + rn[:, 1] - 1.5 * rn[:, 2]
        alpha = np.std(X) / (np.std(Y) + 1e-9)
        S = X - alpha * Y
        sortie[debut:debut + L] += hann * (S - S.mean())
    return passe_bande(sortie, fs)


def rppg_pos(rgb, fs, win_sec=1.6):
    """POS (Wang et al., 2017)."""
    n = len(rgb)
    L = int(round(win_sec * fs))
    P = np.array([[0, 1, -1], [-2, 1, 1]])
    H = np.zeros(n)
    for fin in range(L, n + 1):
        seg = rgb[fin - L:fin]
        S = P @ (seg / seg.mean(0)).T
        h = S[0] + (np.std(S[0]) / (np.std(S[1]) + 1e-9)) * S[1]
        H[fin - L:fin] += h - h.mean()
    return passe_bande(H, fs)


METHODE_FN = {"VERT": rppg_vert, "CHROM": rppg_chrom, "POS": rppg_pos}


def _spectre(x, fs, nfft):
    x = (x - np.mean(x)) * signal.windows.hann(len(x))
    return np.fft.rfftfreq(nfft, 1 / fs), np.abs(np.fft.rfft(x, n=nfft)) ** 2


def bpm_fft(x, fs, fmin=F_MIN, fmax=F_MAX, nfft=2**14):
    """(BPM, SNR en dB) à partir du pic du spectre dans la bande cardiaque."""
    f, spec = _spectre(x, fs, nfft)
    bande = (f >= fmin) & (f <= fmax)
    f_pic = f[bande][np.argmax(spec[bande])]
    autour = (np.abs(f - f_pic) <= 0.1) | (np.abs(f - 2 * f_pic) <= 0.2)
    utile, bruit = spec[bande & autour].sum(), spec[bande & ~autour].sum()
    return 60 * f_pic, 10 * np.log10(utile / (bruit + 1e-12) + 1e-12)


def ratio_pics(x, fs, fmin=F_MIN, fmax=F_MAX, nfft=2**14):
    """Puissance du pic principal / puissance du 2e pic (hors voisinage ±0,2 Hz)."""
    f, spec = _spectre(x, fs, nfft)
    bande = (f >= fmin) & (f <= fmax)
    fb, sb = f[bande], spec[bande]
    i = np.argmax(sb)
    autres = sb[np.abs(fb - fb[i]) > 0.2]
    return float(sb[i] / (autres.max() + 1e-12)) if len(autres) else 1.0


def ppg_reference(gt, n_images, fs_video):
    """Rééchantillonne le PPG et le BPM de l'oxymètre sur les instants des images vidéo."""
    t_vid = np.arange(n_images) / fs_video
    return np.interp(t_vid, gt["t"], gt["ppg"]), np.interp(t_vid, gt["t"], gt["hr"])

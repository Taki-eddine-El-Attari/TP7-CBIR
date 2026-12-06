"""Descripteurs calcules a partir de la forme et de son contour externe.

Trente valeurs : quatre descripteurs geometriques, sept moments de Hu,
trois statistiques de la signature radiale et seize descripteurs de Fourier.
Toutes sont invariantes par translation, changement d'echelle et rotation.
"""

import cv2
import numpy as np

import config

NOMS = (["compacite", "solidite", "rectangularite", "elongation"]
        + [f"hu{i + 1}" for i in range(7)]
        + ["radial_ecart", "radial_min", "radial_max"]
        + [f"fourier{i + 1}" for i in range(config.N_FOURIER)])


def contour_principal(b):
    """Le contour externe de la plus grande forme, en coordonnees (x, y)."""
    contours, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("contour introuvable")
    return max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)


def _fourier(points, n=config.N_FOURIER, m=config.N_POINTS):
    """Modules des coefficients de Fourier de la signature complexe du contour.

    Le contour est reechantillonne a m points pour que les frequences soient
    comparables d'une image a l'autre. Invariances : translation (coefficient
    continu annule), echelle (division par le module de Z1), rotation et point
    de depart (on ne conserve que les modules). Les basses frequences portant
    la forme se trouvent aux deux extremites du spectre : on en prend n/2 de
    chaque cote.
    """
    idx = np.linspace(0, len(points) - 1, m)
    base = np.arange(len(points))
    z = np.interp(idx, base, points[:, 0]) + 1j * np.interp(idx, base, points[:, 1])
    Z = np.fft.fft(z)
    Z[0] = 0
    reference = abs(Z[1]) if abs(Z[1]) > 0 else 1.0
    moitie = n // 2
    return np.concatenate([np.abs(Z[2:2 + moitie]),
                           np.abs(Z[-(n - moitie):])]) / reference


def _signature_radiale(points, centre):
    """Dispersion de la distance centroide-contour, normalisee par sa moyenne."""
    r = np.linalg.norm(points - centre, axis=1)
    moyenne = r.mean() if r.mean() > 0 else 1.0
    return np.array([r.std() / moyenne, r.min() / moyenne, r.max() / moyenne])


def descripteurs(b):
    """Vecteur de caracteristiques calcule a partir de la forme et de son contour."""
    cnt = contour_principal(b)
    cnt32 = cnt.astype(np.float32).reshape(-1, 1, 2)
    aire = max(cv2.contourArea(cnt32), 1.0)
    # le perimetre est mesure sur une approximation polygonale : la chaine de
    # pixels brute surestime la longueur d'autant plus que la forme a ete
    # agrandie (effet d'escalier), ce qui ferait dependre la compacite de la
    # resolution de l'image source plutot que de la forme.
    perimetre = max(cv2.arcLength(cv2.approxPolyDP(cnt32, config.EPS_POLY, True),
                                  True), 1.0)
    aire_enveloppe = max(cv2.contourArea(cv2.convexHull(cnt32)), 1.0)
    _, _, w, h = cv2.boundingRect(cnt32)

    m = cv2.moments(b, binaryImage=True)
    centre = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
    mu20, mu02, mu11 = (m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"])
    ecart = np.sqrt(max(4 * mu11 ** 2 + (mu20 - mu02) ** 2, 0.0))
    grand, petit = (mu20 + mu02 + ecart) / 2, (mu20 + mu02 - ecart) / 2
    elongation = np.sqrt(max(petit, 0.0) / grand) if grand > 0 else 1.0

    hu = cv2.HuMoments(m).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)    # compression d'echelle

    return np.concatenate([
        [4 * np.pi * aire / perimetre ** 2,             # compacite
         aire / aire_enveloppe,                         # solidite
         aire / max(w * h, 1),                          # rectangularite
         elongation],
        hu,
        _signature_radiale(cnt, centre),
        _fourier(cnt),
    ])

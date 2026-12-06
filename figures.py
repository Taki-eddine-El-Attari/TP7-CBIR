"""Toutes les sorties graphiques du systeme.

Regroupees ici pour que les autres modules n'aient pas a connaitre matplotlib.
"""

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")           # pas d'affichage : on enregistre des fichiers
import matplotlib.pyplot as plt
import numpy as np

import config
import contour
import pretraitement
import squelette


def planche(requete, resultats, sortie):
    """La requete et les images retournees, cote a cote."""
    n = len(resultats) + 1
    fig, axes = plt.subplots(1, n, figsize=(1.6 * n, 2.4))
    axes[0].imshow(cv2.imread(str(requete), cv2.IMREAD_GRAYSCALE), cmap="gray")
    axes[0].set_title(f"requete\n{Path(requete).name}", fontsize=7, color="tab:blue")
    for ax, (nom, classe, d) in zip(axes[1:], resultats):
        ax.imshow(cv2.imread(str(config.IMAGES / nom), cv2.IMREAD_GRAYSCALE),
                  cmap="gray")
        ax.set_title(f"{nom}\nd = {d:.2f}", fontsize=7)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(sortie, dpi=110)
    plt.close(fig)
    return sortie


def courbe_precision_rappel(resultats, niveaux, metrique, sortie):
    """Une courbe par famille de descripteurs, sur le meme graphique."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for famille, r in resultats.items():
        ax.plot(niveaux, r["courbe"], marker="o", ms=4,
                label=f"{famille} (mAP = {r['mAP']:.3f})")
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Precision")
    ax.set_title(f"Courbes precision-rappel (distance {metrique})")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(sortie, dpi=130)
    plt.close(fig)
    return sortie


def figure_pretraitement(chemin, sortie=None):
    """Les etapes : image source, binarisation, forme normalisee, contour,
    squelette elague."""
    img = cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(chemin)
    _, brut = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    b = pretraitement.charger_binaire(chemin)
    sq = squelette.squelette_elague(b)

    trace = np.zeros((*b.shape, 3), np.uint8)
    cv2.drawContours(trace, [contour.contour_principal(b).astype(np.int32)], -1,
                     (255, 255, 255), 1)
    superposition = np.dstack([b * 60] * 3)
    superposition[sq == 1] = (255, 60, 60)

    etapes = [(f"source ({img.shape[1]}x{img.shape[0]})", img),
              ("seuillage d'Otsu", brut * 255),
              (f"normalisee ({b.shape[1]}x{b.shape[0]})", b * 255),
              ("contour externe", trace),
              ("squelette elague", superposition)]
    fig, axes = plt.subplots(1, len(etapes), figsize=(2.3 * len(etapes), 2.8))
    for ax, (titre, im) in zip(axes, etapes):
        ax.imshow(im, cmap=None if im.ndim == 3 else "gray")
        ax.set_title(titre, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    sortie = sortie or config.STORAGE / f"pretraitement_{Path(chemin).stem}.png"
    config.STORAGE.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=130)
    plt.close(fig)
    return sortie

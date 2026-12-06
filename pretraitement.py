"""Pretraitement : de l'image JPEG a une forme binaire normalisee.

Chaque etape repond a un defaut mesure de la base : les JPEG ne sont pas
reellement binaires, 28 images sur 180 contiennent des trous de compression,
et les images se presentent sous 80 tailles differentes.
"""

import cv2
import numpy as np

import config


def charger_binaire(chemin, taille=config.TAILLE):
    """Lit une image et renvoie la forme binaire (0/1) normalisee.

    Seuillage d'Otsu (les JPEG fournis ne sont pas reellement binaires :
    la compression introduit une trentaine de niveaux de gris), ouverture
    puis fermeture 3x3 (parasites et trous de compression), plus grande
    composante connexe (on ne garde qu'une forme), recadrage sur la boite
    englobante (invariance a la translation) et mise a l'echelle de la
    plus grande dimension a `taille` px en conservant le rapport d'aspect
    (invariance a l'echelle : la base melange 80 tailles d'image).
    """
    img = cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(chemin)

    _, b = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if b.mean() > 0.5:                      # la forme est toujours le minoritaire
        b = 1 - b
    noyau = np.ones((3, 3), np.uint8)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, noyau)
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, noyau)

    n, etiquettes, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n < 2:
        raise ValueError(f"aucune forme detectee dans {chemin}")
    principal = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return boucher_trous(normaliser((etiquettes == principal).astype(np.uint8), taille))


def boucher_trous(b, seuil=None):
    """Comble les trous interieurs dont l'aire est inferieure a `seuil` fois
    celle de la forme.

    Ce sont des artefacts de la compression JPEG : 28 des 180 images en
    contiennent. Chacun ouvre un cycle parasite dans le squelette, donc des
    dizaines de points de branchement qui ne decrivent plus la forme. Les
    trous plus grands sont conserves : ils appartiennent a la silhouette.
    """
    seuil = config.SEUIL_TROU if seuil is None else seuil
    n, etiquettes, stats, _ = cv2.connectedComponentsWithStats(
        (b == 0).astype(np.uint8), connectivity=4)
    if n < 3:                               # rien d'autre que le fond exterieur
        return b
    exterieur = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    aire = seuil * b.sum()
    petits = [i for i in range(1, n)
              if i != exterieur and stats[i, cv2.CC_STAT_AREA] < aire]
    if petits:
        b = b.copy()
        b[np.isin(etiquettes, petits)] = 1
    return b


def normaliser(b, taille=config.TAILLE):
    """Recadre la forme sur sa boite englobante et porte sa plus grande
    dimension a `taille` px, en conservant le rapport d'aspect."""
    x, y, w, h = cv2.boundingRect(b)
    b = b[y:y + h, x:x + w]
    facteur = taille / max(w, h)
    dims = (max(8, round(w * facteur)), max(8, round(h * facteur)))
    b = (cv2.resize(b * 255, dims, interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)
    return np.pad(b, 2)                     # marge : la forme ne touche pas le bord

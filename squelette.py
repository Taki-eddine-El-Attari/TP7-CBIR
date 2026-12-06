"""Squelettisation de Zhang-Suen et descripteurs tires du squelette.

Neuf valeurs : extremites, points de branchement, longueur normalisee,
branches et leurs longueurs, epaisseur locale de la forme, boucles.

L'amincissement est repris du TP6 (ex5.py), avec une difference signalee
dans `zhang_suen`.
"""

import cv2
import numpy as np

import config

NOMS = ["pts_terminaux", "pts_branchement", "longueur_norm", "nb_branches",
        "branche_moyenne", "branche_max", "epaisseur_moyenne",
        "epaisseur_max", "nb_boucles"]


# --------------------------------------------------------------------------
# Amincissement
# --------------------------------------------------------------------------

def _voisinage(img):
    """Retourne P1..P8 sous forme de 8 tableaux de meme taille que img."""
    p = np.pad(img, 1)
    return [p[0:-2, 0:-2], p[0:-2, 1:-1], p[0:-2, 2:], p[1:-1, 2:],
            p[2:, 2:], p[2:, 1:-1], p[2:, 0:-2], p[1:-1, 0:-2]]


def _sous_iteration(img, impaire):
    """Une sous-iteration. Modifie img en place, retourne le nombre supprime."""
    P = _voisinage(img)
    P1, P2, _, P4, _, P6, _, P8 = P

    B = sum(v.astype(np.int16) for v in P)
    sequence = P + [P1]                     # circulaire : ... P8 puis retour a P1
    A = sum(((sequence[i] == 0) & (sequence[i + 1] == 1)) for i in range(8))

    a_supprimer = (img == 1) & (B >= 2) & (B <= 6) & (A == 1)
    if impaire:
        a_supprimer &= (P4 == 0) | (P6 == 0) | ((P2 == 0) & (P8 == 0))
    else:
        a_supprimer &= (P2 == 0) | (P8 == 0) | ((P4 == 0) & (P6 == 0))

    img[a_supprimer] = 0
    return int(a_supprimer.sum())


def zhang_suen(binaire, max_iterations=200):
    """binaire : tableau 2D, non nul = objet. Retourne le squelette (0/1)."""
    img = (np.asarray(binaire) > 0).astype(np.uint8)
    for _ in range(max_iterations):
        precedent = img.copy()
        n_impaire = _sous_iteration(img, impaire=True)
        n_paire = _sous_iteration(img, impaire=False)
        if not img.any():
            return precedent
        if n_impaire == 0 and n_paire == 0:
            return img
    raise RuntimeError("squelettisation non convergente")


# --------------------------------------------------------------------------
# Structure du squelette
# --------------------------------------------------------------------------

def nombre_de_croisements(sq):
    """Transitions 0 -> 1 autour de chaque pixel du squelette (Rutovitz) :
    1 = extremite, 2 = point de courbe, 3 et plus = point de branchement.

    Compter les voisins ne suffit pas : dans une ligne en escalier, un simple
    point de courbe compte jusqu'a quatre voisins en 8-connexite.
    """
    P = _voisinage(sq)
    sequence = P + [P[0]]
    croisements = sum(((sequence[i] == 0) & (sequence[i + 1] == 1)).astype(np.int16)
                      for i in range(8))
    return croisements * sq


def branches(sq):
    """Separe le squelette en branches : extremites, noeuds, segments etiquetes.

    Les noeuds sont dilates avant d'etre retires : effacer le seul pixel
    central ne separe pas les branches, qui restent reliees en diagonale
    autour de lui.
    """
    voisins = sum(v.astype(np.int16) for v in _voisinage(sq)) * sq
    extremites = (sq == 1) & (voisins == 1)
    noeuds = (sq == 1) & (nombre_de_croisements(sq) >= 3)

    segments = sq.copy()
    segments[cv2.dilate(noeuds.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    n_seg, etiquettes = cv2.connectedComponents(segments, connectivity=8)
    return extremites, noeuds, n_seg, etiquettes


def elaguer(sq, seuil):
    """Supprime les barbules : branches terminales de moins de `seuil` pixels.

    Une irregularite du contour de quelques pixels engendre une branche
    parasite ; sans elagage le nombre d'extremites et de branches mesure la
    rugosite du contour plutot que la structure de la forme.
    """
    for _ in range(3):                      # elaguer peut reveler de nouvelles barbules
        extremites, _, n_seg, etiquettes = branches(sq)
        if n_seg < 2:
            return sq
        tailles = np.bincount(etiquettes.ravel())
        barbules = [i for i in range(1, n_seg)
                    if tailles[i] < seuil and extremites[etiquettes == i].any()]
        if not barbules:
            return sq
        sq = sq.copy()
        sq[np.isin(etiquettes, barbules)] = 0
    return sq


def squelette_elague(b):
    """Le squelette de la forme `b`, debarrasse de ses barbules."""
    sq = zhang_suen(b)
    if not sq.any():
        return sq
    return elaguer(sq, config.SEUIL_BARBULE * np.sqrt(float(b.sum())))


# --------------------------------------------------------------------------
# Descripteurs
# --------------------------------------------------------------------------

def descripteurs(b):
    """Vecteur de caracteristiques calcule a partir du squelette de la forme."""
    sq = squelette_elague(b)
    longueur = float(sq.sum())
    if longueur == 0:
        return np.zeros(len(NOMS))

    extremites, noeuds, n_seg, etiquettes = branches(sq)
    n_terminaux = int(extremites.sum())
    n_branchement = int(noeuds.sum())
    tailles = (np.bincount(etiquettes.ravel())[1:].astype(np.float64)
               if n_seg > 1 else np.array([0.0]))

    # boucles : trous du squelette. connectedComponents etiquette le
    # complementaire (4-connexite) ; on retire l'etiquette 0 (le squelette
    # lui-meme) et la composante exterieure, le reste est une boucle.
    n_fond, _ = cv2.connectedComponents((sq == 0).astype(np.uint8), connectivity=4)
    n_boucles = max(n_fond - 2, 0)

    # epaisseur locale de la forme le long du squelette
    rayons = cv2.distanceTransform(b, cv2.DIST_L2, 5)[sq == 1]
    echelle = np.sqrt(float(b.sum())) or 1.0

    return np.array([
        n_terminaux,
        n_branchement,
        longueur / echelle,
        len(tailles),
        tailles.mean() / longueur,
        tailles.max() / longueur,
        rayons.mean() / echelle,
        rayons.max() / echelle,
        n_boucles,
    ], dtype=np.float64)

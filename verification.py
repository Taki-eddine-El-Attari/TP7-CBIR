"""Controle des descripteurs sur des formes dont on connait la reponse.

Lance par `python cbir.py check`. Chaque assertion correspond a une propriete
que les descripteurs doivent verifier : si l'une casse, le descripteur en
cause est nomme par l'erreur.
"""

import cv2
import numpy as np

import contour
import pretraitement
import squelette


def _disque(rayon):
    img = np.zeros((2 * rayon + 40, 2 * rayon + 40), np.uint8)
    cv2.circle(img, (rayon + 20, rayon + 20), rayon, 1, -1)
    return pretraitement.normaliser(img)


def _croix(longueur):
    img = np.zeros((longueur + 40, longueur + 40), np.uint8)
    centre, epaisseur = (longueur + 40) // 2, max(4, longueur // 12)
    img[centre - epaisseur:centre + epaisseur, 20:longueur + 20] = 1
    img[20:longueur + 20, centre - epaisseur:centre + epaisseur] = 1
    return pretraitement.normaliser(img)


def verifier():
    disque = _disque(110)
    carre = pretraitement.normaliser(np.pad(np.ones((120, 120), np.uint8), 20))

    dc, ca = contour.descripteurs(disque), contour.descripteurs(carre)
    assert dc[0] > 0.95, dc[0]                   # compacite du disque proche de 1
    assert ca[0] < dc[0], (ca[0], dc[0])         # le carre est moins compact
    assert ca[2] > 0.95, ca[2]                   # rectangularite du carre proche de 1
    assert dc[1] > 0.95 and ca[1] > 0.95         # deux formes convexes

    barre = np.zeros((80, 220), np.uint8)
    barre[35:45, 20:200] = 1
    sb = squelette.descripteurs(barre)
    assert sb[0] == 2, sb[0]                     # une barre a deux extremites
    assert sb[8] == 0, sb[8]                     # et aucune boucle

    anneau = np.zeros((220, 220), np.uint8)
    cv2.circle(anneau, (110, 110), 80, 1, -1)
    cv2.circle(anneau, (110, 110), 50, 0, -1)
    assert squelette.descripteurs(anneau)[8] == 1   # un anneau : une boucle

    # invariance a l'echelle : meme forme, deux resolutions sources
    petit = contour.descripteurs(_disque(55))
    assert np.allclose(dc[:4], petit[:4], atol=0.05), np.abs(dc[:4] - petit[:4])
    assert np.allclose(squelette.descripteurs(_croix(120)),
                       squelette.descripteurs(_croix(240)), atol=0.05)

    # une forme tres compacte garde un squelette non vide
    assert squelette.zhang_suen(disque).any()
    sc = squelette.descripteurs(_croix(240))
    assert sc[0] == 4 and sc[3] == 4, sc    # une croix : 4 extremites, 4 branches
    print("verification ok")

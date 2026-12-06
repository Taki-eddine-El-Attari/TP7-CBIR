"""Recherche : standardisation des descripteurs, distances, plus proches voisins."""

import numpy as np

import config
import contour
import indexation
import pretraitement
import squelette


def _standardiser(X):
    """Centre-reduit chaque dimension : sans cela les dimensions de grande
    amplitude (longueurs, moments de Hu) ecraseraient les rapports dans [0, 1]."""
    mu, sigma = X.mean(axis=0), X.std(axis=0)
    sigma[sigma == 0] = 1.0
    return mu, sigma


def espace(index, famille):
    """Retourne (base standardisee, projection d'un vecteur, blocs utilises).

    Pour `concat`, chaque famille est divisee par la racine de son nombre de
    dimensions afin que les deux contribuent a parts egales a la distance,
    malgre leurs tailles differentes (30 contre 9), puis le bloc squelette
    recoit le poids `config.POIDS_SQUELETTE`.
    """
    if famille not in config.FAMILLES:
        raise SystemExit(f"famille inconnue : {famille} (parmi {config.FAMILLES})")
    blocs = {"contour": ["contour"], "squelette": ["squelette"],
             "concat": ["contour", "squelette"]}[famille]
    stats = [_standardiser(index[b]) for b in blocs]

    def projeter(vecteurs):
        """vecteurs : dict {nom_bloc: tableau (n, d)} -> matrice (n, D)."""
        morceaux = []
        for nom, (mu, sigma) in zip(blocs, stats):
            z = (vecteurs[nom] - mu) / sigma
            if len(blocs) > 1:
                z = z / np.sqrt(z.shape[1])
                if nom == "squelette":
                    z = z * config.POIDS_SQUELETTE
            morceaux.append(z)
        return np.hstack(morceaux)

    base = projeter({b: index[b] for b in blocs})
    return base, projeter, blocs


def distances(X, q, metrique=config.METRIQUE_DEFAUT):
    """Distance entre chaque ligne de X et le vecteur q."""
    if metrique == "euclidienne":
        return np.linalg.norm(X - q, axis=1)
    if metrique == "manhattan":
        return np.abs(X - q).sum(axis=1)
    if metrique == "cosinus":
        normes = np.linalg.norm(X, axis=1) * np.linalg.norm(q)
        return 1 - (X @ q) / np.where(normes == 0, 1.0, normes)
    raise SystemExit(f"metrique inconnue : {metrique} (parmi {config.METRIQUES})")


def rechercher(requete, famille="concat", k=10, metrique=config.METRIQUE_DEFAUT,
               index=None):
    """Les k images de la base les plus proches de `requete`.

    Renvoie une liste de (nom de fichier, classe, distance), par distance
    croissante. La requete subit exactement les memes traitements que les
    images indexees.
    """
    index = index if index is not None else indexation.charger_index()
    base, projeter, blocs = espace(index, famille)

    b = pretraitement.charger_binaire(requete)
    vecteurs = {"contour": contour.descripteurs(b)[None, :],
                "squelette": squelette.descripteurs(b)[None, :]}
    q = projeter({nom: vecteurs[nom] for nom in blocs})[0]

    d = distances(base, q, metrique)
    ordre = np.argsort(d)[:k]
    return [(str(index["fichiers"][i]), str(index["classes"][i]), float(d[i]))
            for i in ordre]

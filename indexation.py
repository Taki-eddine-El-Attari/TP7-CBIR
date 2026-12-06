"""Indexation : calcul et enregistrement des descripteurs de toute la base.

Produit `storage/index.npz` (les deux matrices de descripteurs, les noms de
fichiers et les classes) et `storage/caracteristiques.csv` (le meme contenu,
lisible dans un tableur).
"""

import re
from pathlib import Path

import numpy as np

import config
import contour
import pretraitement
import squelette


def classe_de(chemin):
    """La verite terrain est le prefixe du nom de fichier : apple-13.jpg -> apple."""
    return re.match(r"[A-Za-z]+", Path(chemin).stem).group(0).lower()


def indexer(dossier=config.IMAGES, sortie=config.INDEX):
    """Calcule les deux vecteurs de chaque image de `dossier` et les enregistre."""
    fichiers = sorted(Path(dossier).glob("*.jpg"))
    if not fichiers:
        raise SystemExit(f"aucune image dans {dossier}")

    v_contour, v_squelette = [], []
    for i, f in enumerate(fichiers, 1):
        b = pretraitement.charger_binaire(f)
        v_contour.append(contour.descripteurs(b))
        v_squelette.append(squelette.descripteurs(b))
        print(f"\r  {i}/{len(fichiers)}  {f.name:<20}", end="", flush=True)
    print()

    sortie.parent.mkdir(parents=True, exist_ok=True)
    v_contour, v_squelette = np.array(v_contour), np.array(v_squelette)
    noms = np.array([f.name for f in fichiers])
    classes = np.array([classe_de(f) for f in fichiers])
    np.savez(sortie, fichiers=noms, classes=classes,
             contour=v_contour, squelette=v_squelette,
             noms_contour=np.array(contour.NOMS),
             noms_squelette=np.array(squelette.NOMS))

    csv = config.STORAGE / "caracteristiques.csv"
    entete = ["fichier", "classe"] + contour.NOMS + squelette.NOMS
    with open(csv, "w", encoding="utf-8") as fh:
        fh.write(";".join(entete) + "\n")
        for nom, cl, vc, vs in zip(noms, classes, v_contour, v_squelette):
            valeurs = ";".join(f"{v:.6g}" for v in np.concatenate([vc, vs]))
            fh.write(f"{nom};{cl};{valeurs}\n")

    print(f"{len(fichiers)} images indexees "
          f"({v_contour.shape[1]} descripteurs de contour, "
          f"{v_squelette.shape[1]} de squelette)")
    print(f"  -> {sortie}")
    print(f"  -> {csv}")
    return sortie


def charger_index(chemin=config.INDEX):
    """Relit l'index enregistre par `indexer`."""
    if not Path(chemin).exists():
        raise SystemExit("index absent : lancer d'abord `python cbir.py index`")
    return np.load(chemin)

"""Chemins et constantes reglables du systeme CBIR.

Tous les modules lisent leurs reglages ici, par `config.NOM`, de sorte qu'une
valeur modifiee a l'execution (balayage d'un seuil, par exemple) soit prise en
compte par les fonctions qui l'utilisent.
"""

from pathlib import Path

# Emplacements
DOSSIER = Path(__file__).resolve().parent
IMAGES = DOSSIER / "Formes"
STORAGE = DOSSIER / "storage"
INDEX = STORAGE / "index.npz"

# Pretraitement
TAILLE = 256        # plus grande dimension apres normalisation d'echelle
SEUIL_TROU = 0.01   # trou comble si son aire est sous 1 % de celle de la forme

# Descripteurs de contour
N_FOURIER = 16      # descripteurs de Fourier conserves (8 basses freq. de chaque signe)
N_POINTS = 128      # points de contour reechantillonnes avant la FFT
EPS_POLY = 2.0      # tolerance (px) de l'approximation polygonale du perimetre

# Descripteurs de squelette
SEUIL_BARBULE = 0.2  # barbule elaguee si plus courte que 0.2 * racine(aire)

# Recherche
POIDS_SQUELETTE = 0.4  # poids du bloc squelette dans la concatenation
FAMILLES = ("contour", "squelette", "concat")
METRIQUES = ("euclidienne", "manhattan", "cosinus")
METRIQUE_DEFAUT = "manhattan"   # la plus performante sur cette base (voir eval)

"""Evaluation leave-one-out et comparaison des familles de descripteurs.

Chacune des images de la base sert a son tour de requete contre toutes les
autres. Une image retournee est pertinente si elle appartient a la meme
classe que la requete. Les classes d'une seule image sont ignorees : aucune
reponse pertinente n'y est possible.
"""

import numpy as np

import config
import figures
import indexation
import recherche


def mesures(base, classes, metrique, niveaux):
    """P@5, P@10, R@10, mAP, courbe precision-rappel et AP par classe."""
    n = len(classes)
    D = np.array([recherche.distances(base, base[i], metrique) for i in range(n)])
    np.fill_diagonal(D, np.inf)             # une requete ne se retourne pas elle-meme
    ordre = np.argsort(D, axis=1)[:, :n - 1]
    pertinents = classes[ordre] == classes[:, None]

    rangs = np.arange(1, n)
    cumul = np.cumsum(pertinents, axis=1)
    precision = cumul / rangs
    total = pertinents.sum(axis=1)
    valides = total > 0                      # classe a une seule image : ignoree

    ap = np.where(valides,
                  (precision * pertinents).sum(axis=1) / np.maximum(total, 1), 0)
    rappel = cumul / np.maximum(total, 1)[:, None]

    courbe = np.zeros(len(niveaux))
    for j, niveau in enumerate(niveaux):
        atteint = rappel >= niveau
        maxima = np.where(atteint, precision, 0).max(axis=1)
        courbe[j] = maxima[valides].mean()

    return {
        "P@5": precision[valides, 4].mean(),
        "P@10": precision[valides, 9].mean(),
        "R@10": rappel[valides, 9].mean(),
        "mAP": ap[valides].mean(),
        "courbe": courbe,
        "ignorees": int((~valides).sum()),
        "par_classe": {c: ap[valides & (classes == c)].mean()
                       for c in sorted(set(classes))
                       if (valides & (classes == c)).any()},
    }


def evaluer(metrique=config.METRIQUE_DEFAUT, index=None):
    """Compare les trois vecteurs, affiche les mesures et enregistre les sorties."""
    index = index if index is not None else indexation.charger_index()
    classes = index["classes"]
    niveaux = np.linspace(0, 1, 11)

    resultats = {}
    for famille in config.FAMILLES:
        base, _, _ = recherche.espace(index, famille)
        resultats[famille] = mesures(base, classes, metrique, niveaux)

    _afficher(resultats, classes, metrique)
    _enregistrer(resultats, niveaux, metrique)
    return resultats


def _afficher(resultats, classes, metrique):
    print(f"\nEvaluation sur {len(classes)} requetes (leave-one-out), "
          f"distance {metrique}")
    print(f"{'famille':<12}{'P@5':>8}{'P@10':>8}{'R@10':>8}{'mAP':>8}")
    print("-" * 44)
    for famille, r in resultats.items():
        print(f"{famille:<12}{r['P@5']:>8.3f}{r['P@10']:>8.3f}"
              f"{r['R@10']:>8.3f}{r['mAP']:>8.3f}")
    ignorees = next(iter(resultats.values()))["ignorees"]
    if ignorees:
        print(f"\n({ignorees} requete(s) ignoree(s) : classe a une seule image, "
              "aucun vrai positif possible)")

    print("\nAP moyenne par classe")
    print(f"{'classe':<12}" + "".join(f"{f:>12}" for f in config.FAMILLES))
    print("-" * 48)
    for classe in sorted(resultats["contour"]["par_classe"]):
        ligne = "".join(f"{resultats[f]['par_classe'][classe]:>12.3f}"
                        for f in config.FAMILLES)
        print(f"{classe:<12}{ligne}")


def _enregistrer(resultats, niveaux, metrique):
    config.STORAGE.mkdir(parents=True, exist_ok=True)
    csv = config.STORAGE / f"evaluation_{metrique}.csv"
    with open(csv, "w", encoding="utf-8") as fh:
        fh.write("famille;P@5;P@10;R@10;mAP\n")
        for famille, r in resultats.items():
            fh.write(f"{famille};{r['P@5']:.4f};{r['P@10']:.4f};"
                     f"{r['R@10']:.4f};{r['mAP']:.4f}\n")

    figure = figures.courbe_precision_rappel(
        resultats, niveaux, metrique, config.STORAGE / f"courbe_pr_{metrique}.png")
    print(f"\n  -> {csv}\n  -> {figure}")

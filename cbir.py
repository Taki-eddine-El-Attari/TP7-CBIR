"""TP7 - Recherche d'images par le contenu (CBIR) fondee sur la forme.

Point d'entree en ligne de commande. Le traitement est reparti en modules :

    config.py         chemins et constantes reglables
    pretraitement.py  de l'image JPEG a une forme binaire normalisee
    contour.py        les 30 descripteurs de forme et de contour
    squelette.py      Zhang-Suen et les 9 descripteurs de squelette
    indexation.py     calcul et enregistrement des descripteurs de la base
    recherche.py      standardisation, distances, plus proches voisins
    evaluation.py     protocole leave-one-out et mesures comparatives
    figures.py        planches d'images et courbes
    verification.py   controle des descripteurs sur des formes connues

Utilisation :
    python cbir.py index
    python cbir.py search Formes/apple-3.jpg --famille concat -k 10
    python cbir.py eval --metrique manhattan
    python cbir.py figure Formes/camel-8.jpg
    python cbir.py check
"""

import argparse
from pathlib import Path

import config
import evaluation
import figures
import indexation
import recherche
import verification


def _chemin_image(nom):
    """Accepte un chemin complet ou un simple nom de fichier de la base."""
    chemin = Path(nom)
    return chemin if chemin.exists() else config.IMAGES / nom


def _afficher_resultats(requete, resultats, famille, metrique):
    attendue = indexation.classe_de(requete)
    print(f"\nRequete : {requete.name} (classe {attendue})")
    print(f"Descripteurs : {famille}   distance : {metrique}\n")
    print(f"{'rang':<6}{'image':<20}{'classe':<12}{'distance':>10}")
    print("-" * 52)
    bons = 0
    for rang, (nom, classe, d) in enumerate(resultats, 1):
        juste = classe == attendue
        bons += juste
        print(f"{rang:<6}{nom:<20}{classe:<12}{d:>10.4f}  {'ok' if juste else ''}")
    print(f"\nPrecision@{len(resultats)} = {bons / len(resultats):.2f}")


def main():
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sous = parseur.add_subparsers(dest="commande", required=True)

    sous.add_parser("index", help="calcule et enregistre les descripteurs")

    p = sous.add_parser("search", help="recherche les images les plus similaires")
    p.add_argument("requete")
    p.add_argument("--famille", default="concat", choices=config.FAMILLES)
    p.add_argument("--metrique", default=config.METRIQUE_DEFAUT,
                   choices=config.METRIQUES)
    p.add_argument("-k", type=int, default=10)

    p = sous.add_parser("eval", help="compare les familles de descripteurs")
    p.add_argument("--metrique", default=config.METRIQUE_DEFAUT,
                   choices=config.METRIQUES)

    p = sous.add_parser("figure", help="illustre la chaine de pretraitement")
    p.add_argument("image")

    sous.add_parser("check", help="verifie les descripteurs sur des formes connues")
    args = parseur.parse_args()

    if args.commande == "index":
        indexation.indexer()
    elif args.commande == "check":
        verification.verifier()
    elif args.commande == "eval":
        evaluation.evaluer(args.metrique)
    elif args.commande == "figure":
        print(f"  -> {figures.figure_pretraitement(_chemin_image(args.image))}")
    else:
        requete = _chemin_image(args.requete)
        resultats = recherche.rechercher(requete, args.famille, args.k, args.metrique)
        _afficher_resultats(requete, resultats, args.famille, args.metrique)

        config.STORAGE.mkdir(parents=True, exist_ok=True)
        sortie = config.STORAGE / f"recherche_{requete.stem}_{args.famille}.png"
        print(f"  -> {figures.planche(requete, resultats, sortie)}")


if __name__ == "__main__":
    main()

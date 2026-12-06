# TP7 - Recherche d'images par le contenu (CBIR) fondée sur la forme

Moteur de recherche d'images qui, à partir d'une silhouette binaire donnée en requête,
retrouve les formes les plus semblables parmi les 180 images de la base. La similarité
repose uniquement sur la forme : aucune couleur ni texture n'intervient.

Deux familles de descripteurs sont calculées pour chaque image, puis comparées :

- **forme / contour** (30 valeurs) : compacité, solidité, rectangularité, élongation,
  7 moments de Hu, signature radiale, 16 descripteurs de Fourier ;
- **squelette** (9 valeurs) : points terminaux, points de branchement, longueur
  normalisée, nombre de branches, longueur moyenne et maximale des branches,
  épaisseur moyenne et maximale, nombre de boucles.

## Utilisation

```bash
python cbir.py check                 # vérifie les descripteurs sur des formes connues
python cbir.py index                 # calcule et enregistre les descripteurs (~16 s)
python cbir.py search Formes/apple-3.jpg --famille concat -k 10
python cbir.py eval --metrique manhattan
python cbir.py figure Formes/camel-8.jpg
```

`search` accepte `--famille contour|squelette|concat`, `--metrique euclidienne|manhattan|cosinus`
et `-k`. L'indexation doit être lancée avant toute recherche.

## Organisation

Le code est réparti en modules, un par étape de la chaîne. Les dépendances vont
toujours dans le même sens, de `config` vers `evaluation`, sans cycle.

| Module | Rôle |
| --- | --- |
| `config.py` | Chemins et constantes réglables |
| `pretraitement.py` | De l'image JPEG à la forme binaire normalisée |
| `contour.py` | Les 30 descripteurs de forme et de contour |
| `squelette.py` | Zhang-Suen et les 9 descripteurs de squelette |
| `indexation.py` | Calcul et enregistrement des descripteurs de la base |
| `recherche.py` | Standardisation, distances, plus proches voisins |
| `evaluation.py` | Protocole leave-one-out et mesures comparatives |
| `figures.py` | Planches d'images et courbes |
| `verification.py` | Contrôle des descripteurs sur des formes connues |
| `cbir.py` | Ligne de commande, et rien d'autre |

| Dossier | Contenu |
| --- | --- |
| `Formes/` | Les 180 images téléchargées, jamais modifiées |
| `storage/` | Données générées : index, mesures, courbes, planches d'images |
| `Rapport/` | Sources LaTeX du rapport et figures |
| `Rapport_TP7.pdf` | Rapport final |

Dans l'archive remise, les sorties de `storage/` sont regroupées dans `resultats/`,
les sources LaTeX ne sont pas incluses, et le dossier `Formes/` non plus puisqu'il est
fourni avec le sujet : le replacer à côté de `cbir.py` avant de relancer l'indexation.
L'index binaire `index.npz` n'y figure pas non plus : `python cbir.py index` le recrée.

## Fichiers de résultats

Contenu de `storage/` (`resultats/` dans l'archive) :

| Fichier | Contenu | Produit par |
| --- | --- | --- |
| `index.npz` | Index binaire NumPy : noms des fichiers, classes, matrice des 30 descripteurs de contour, matrice des 9 descripteurs de squelette, noms des descripteurs. Lu par `search` et `eval` | `index` |
| `caracteristiques.csv` | Le même contenu en clair : une ligne par image (fichier, classe, puis les 39 descripteurs), séparateur `;` | `index` |
| `evaluation_manhattan.csv` | P@5, P@10, R@10 et mAP de chaque famille (contour, squelette, concaténation) avec la distance de Manhattan | `eval --metrique manhattan` |
| `evaluation_euclidienne.csv` | Les mêmes mesures avec la distance euclidienne | `eval --metrique euclidienne` |
| `evaluation_cosinus.csv` | Les mêmes mesures avec la distance cosinus | `eval --metrique cosinus` |
| `eval_manhattan.txt` | Sortie console complète de l'évaluation : tableau global, puis AP moyenne de chaque classe pour chaque famille | sortie de `eval --metrique manhattan` |
| `eval_euclidienne.txt` | Idem, distance euclidienne | sortie de `eval --metrique euclidienne` |
| `eval_cosinus.txt` | Idem, distance cosinus | sortie de `eval --metrique cosinus` |
| `courbe_pr_manhattan.png` | Courbes précision-rappel moyennes des trois familles, distance de Manhattan (figure du rapport) | `eval --metrique manhattan` |
| `courbe_pr_euclidienne.png` | Idem, distance euclidienne | `eval --metrique euclidienne` |
| `courbe_pr_cosinus.png` | Idem, distance cosinus | `eval --metrique cosinus` |
| `recherche_apple-3_concat.png` | Requête `apple-3.jpg` et ses 10 plus proches voisins avec leur distance, vecteur concaténé : tous sont des pommes | `search ... --famille concat` |
| `recherche_classic-4_contour.png` | Requête `classic-4.jpg` avec le seul contour : cas d'échec, trois chauves-souris parmi les voitures (figure du rapport) | `search ... --famille contour` |
| `recherche_classic-4_concat.png` | Même requête avec le vecteur concaténé : il reste deux chauves-souris et une cloche | `search ... --famille concat` |
| `recherche_chopper-07_squelette.png` | Requête `chopper-07.jpg` avec le seul squelette, 5 voisins : tous des hélicoptères, classe où le squelette dépasse le contour | `search ... --famille squelette -k 5` |
| `pretraitement_camel-8.png` | Étapes du prétraitement sur `camel-8.jpg` : image source, binarisation, forme normalisée, contour, squelette élagué | `figure Formes/camel-8.jpg` |
| `pretraitement_bird-3.png` | Les mêmes étapes sur `bird-3.jpg` | `figure Formes/bird-3.jpg` |
| `effet_trous.png` | Squelette de `bird-3.jpg` avec et sans bouchage des trous (figure du rapport) | figure du rapport |
| `base_classes.png` | Un exemple de chaque classe de la base (figure du rapport) | figure du rapport |

Sur les planches `recherche_*`, la requête faisant partie de la base, le premier voisin
est l'image elle-même (d = 0,00). L'évaluation, elle, l'exclut (leave-one-out).

## Prétraitements

Les images JPEG fournies ne sont pas réellement binaires et se présentent sous
80 tailles différentes. Chaque image passe donc par :

1. seuillage d'Otsu (la compression laisse une trentaine de niveaux de gris) ;
2. ouverture puis fermeture 3x3 (pixels et trous isolés) ;
3. conservation de la plus grande composante connexe ;
4. bouchage des trous de moins de 1 % de l'aire (28 images sur 180 en contiennent,
   et chacun ouvrait un cycle parasite dans le squelette) ;
5. recadrage sur la boîte englobante, puis mise à l'échelle à 256 px en conservant
   le rapport d'aspect.

## Résultats

Évaluation « leave-one-out » : chacune des 180 images sert de requête contre les 179
autres, la classe étant donnée par le préfixe du nom de fichier. La requête `car-01.jpg`
est écartée, sa classe ne comptant aucune autre image.

| Vecteur | P@5 | P@10 | mAP |
| --- | --- | --- | --- |
| Contour | 0,878 | 0,801 | 0,719 |
| Squelette | 0,782 | 0,683 | 0,592 |
| Concaténation | **0,896** | **0,823** | **0,739** |

(distance de Manhattan, poids 0,4 sur le bloc squelette)

Le contour l'emporte nettement sur le squelette, mais les deux familles sont
complémentaires : leur concaténation dépasse chacune d'elles, et deux classes,
`chopper` et `bird`, sont mieux décrites par le squelette que par le contour.
Le seuil d'élagage des barbules et le poids du squelette sont réglés par balayage
sur cette même base : les chiffres ci-dessus sont donc optimistes.

L'analyse détaillée, la justification des descripteurs, des distances et des métriques,
ainsi que les cas d'échec, se trouvent dans `Rapport_TP7.pdf`.

## Environnement

Python 3.13.5, NumPy 2.3.5, OpenCV 5.0.0, Matplotlib 3.10.7.

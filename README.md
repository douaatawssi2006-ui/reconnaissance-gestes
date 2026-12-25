# Reconnaissance de gestes de la main en temps réel

Mini-projet de vision artificielle : segmentation par soustraction d'arrière-plan, descripteurs
pixels bruts ou HOG, classification k-NN ou SVM, et diaporama commandé par gestes.

Membres du groupe : DOUAA TAWSSI,MARWA MELLAH,SAFAA MELLAH

## Installation

```
pip install -r requirements.txt
```

## Gestes et commandes

| Touche | Geste | Commande du diaporama |
|---|---|---|
| 1 | `fist` : poing fermé | pause |
| 2 | `one_finger` : index levé | sélectionner l'image |
| 3 | `two_fingers` : index et majeur levés | image suivante |
| 4 | `open_hand` : main ouverte | lecture automatique |
| 5 | `thumbs_up` : pouce levé | valider la sélection |

## Utilisation

Lancer toutes les commandes depuis ce dossier, dans cet ordre.

1. **Régler la segmentation.** `python collect_data.py --participant 1 --session 1`, puis `b` avec
   la zone vide, puis `c` avec la main. `python figures_rapport.py seuils` compare les réglages.
   Reporter le meilleur dans `PARAMS` (`preprocessing.py`), puis ne plus le modifier.
2. **Collecter.** Pour chaque participant (1, 2, 3) et chaque session (1, 2) :
   `python collect_data.py --participant 1 --session 1`. Appuyer sur `b`, choisir le geste avec
   `1` à `5`, puis sur espace. Il faut 25 images par geste et par session.
3. **Vérifier.** `python figures_rapport.py dataset`, puis supprimer les silhouettes ratées et les
   remplacer.
4. **Visualiser HOG.** `python figures_rapport.py hog`
5. **Entraîner.** `python train.py` (modèle final M4), ou `python train.py --valider` pour choisir
   le modèle final sur la session 2 des participants d'entraînement.
6. **Évaluer.** `python evaluate.py`
7. **Application.** `python app.py`
8. **Essais réels.** `python app.py --participant participant_03 --condition rotation`, puis `1` à
   `5` (ou `0` sans main) : le geste est noté au bout de 3 secondes. Bilan :
   `python evaluate.py --essais`

Si la mauvaise caméra s'ouvre, ajouter `--source 1`.

## Organisation

| Fichier | Rôle |
|---|---|
| `preprocessing.py` | webcam, ROI, segmentation, morphologie, contour, normalisation |
| `collect_data.py` | collecte des silhouettes |
| `features.py` | pixels bruts, HOG, matrices |
| `train.py` | entraînement de M1 à M4 et modèle final |
| `evaluate.py` | métriques, matrices de confusion, erreurs, bilan des essais |
| `app.py` | application temps réel |
| `figures_rapport.py` | vérification du dataset et figures du rapport |

Le dataset et les modèles ne sont pas dans ce dépôt : lien d'accès privé dans le rapport.

"""Figures et vérifications pour le rapport.

python figures_rapport.py dataset  -> nombre d'images par classe + planche à relire
python figures_rapport.py seuils   -> compare T, noyaux gaussien et morphologique
python figures_rapport.py hog      -> visualisation HOG de chaque geste
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog

import features as ft
import preprocessing as pp

SORTIE = Path("resultats")


def enregistrer(figure, nom):
    SORTIE.mkdir(exist_ok=True)
    figure.tight_layout()
    figure.savefig(SORTIE / nom, dpi=130)
    plt.close(figure)
    print("Figure :", SORTIE / nom)


def dataset():
    d = ft.charger_dataset()
    print(f"{'participant':16s}{'session':9s}" + "".join(f"{g:>13s}" for g in pp.GESTES))
    for p in sorted(set(d["participants"])):
        for s in sorted(set(d["sessions"][d["participants"] == p])):
            ici = (d["participants"] == p) & (d["sessions"] == s)
            print(f"{p:16s}{s:9s}" + "".join(f"{np.sum(ici & (d['y'] == g)):13d}" for g in pp.GESTES))
        for g in pp.GESTES:
            n = np.sum((d["participants"] == p) & (d["y"] == g))
            if n < 50:
                print(f"  ATTENTION {p}/{g} : {n} images, il en faut au moins 50")
    print("Total :", len(d["y"]), "images")
    for p in sorted(set(d["participants"])):
        figure, axes = plt.subplots(5, 10, figsize=(13, 7))
        for ligne, g in zip(axes, pp.GESTES):
            indices = np.flatnonzero((d["participants"] == p) & (d["y"] == g))
            choix = indices[np.linspace(0, len(indices) - 1, min(10, len(indices))).astype(int)]
            for axe in ligne:
                axe.axis("off")
            for axe, i in zip(ligne, choix):
                axe.imshow(d["images"][i], cmap="gray", interpolation="nearest")
            ligne[0].set_title(g, loc="left")
        enregistrer(figure, f"apercu_{p}.png")


def seuils():
    rois = sorted(Path("captures/brut").glob("*_roi.png"))
    if not rois:
        raise SystemExit("Appuyer sur c dans collect_data.py pour créer des images brutes.")
    for chemin in rois:
        roi = pp.charger_image(chemin, cv2.IMREAD_COLOR)
        fond = pp.charger_image(str(chemin).replace("_roi.png", "_fond.png"), cv2.IMREAD_COLOR)
        figure, axes = plt.subplots(4, 3, figsize=(9, 12.5))
        ligne = 0
        for gauss in (3, 5):
            for morpho in (3, 5):
                for axe, seuil in zip(axes[ligne], (15, 30, 50)):
                    p = {**pp.PARAMS, "seuil": seuil, "noyau_gauss": gauss, "noyau_morpho": morpho}
                    r = pp.traiter(roi, pp.pretraiter(fond, p), p)
                    axe.imshow(r.masque_propre, cmap="gray", vmin=0, vmax=255)
                    axe.set_title(f"T={seuil}  gauss {gauss}x{gauss}  morpho {morpho}x{morpho}", fontsize=8)
                    axe.axis("off")
                ligne += 1
        enregistrer(figure, "seuils_" + chemin.name.replace("_roi", ""))


def visualiser_hog():
    d = ft.charger_dataset()
    figure, axes = plt.subplots(2, 5, figsize=(13, 5.5))
    for colonne, g in enumerate(pp.GESTES):
        indices = np.flatnonzero(d["y"] == g)
        for axe in axes[:, colonne]:
            axe.axis("off")
        if len(indices) == 0:
            continue
        image = d["images"][indices[len(indices) // 2]]
        vecteur, dessin = hog(image, visualize=True, **ft.HOG_PARAMS)
        axes[0, colonne].imshow(image, cmap="gray", interpolation="nearest")
        axes[0, colonne].set_title(g)
        axes[1, colonne].imshow(dessin, cmap="inferno")
    print("Dimension HOG :", vecteur.shape)
    enregistrer(figure, "hog_gestes.png")


if __name__ == "__main__":
    actions = {"dataset": dataset, "seuils": seuils, "hog": visualiser_hog}
    if len(sys.argv) != 2 or sys.argv[1] not in actions:
        raise SystemExit(__doc__)
    actions[sys.argv[1]]()

"""Extraction des caractéristiques et construction des matrices (étapes 10 à 12)."""
from pathlib import Path

import numpy as np
from skimage.feature import hog

import preprocessing as pp

HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}


def extraire_pixels(image):
    """4 096 valeurs entre 0 et 1."""
    return image.flatten() / 255.0


def extraire_hog(image, hog_params=HOG_PARAMS):
    """7 x 7 blocs x 4 cellules x 9 orientations = 1 764 valeurs."""
    return hog(image, **hog_params)


def extraire(image, type_features, hog_params=HOG_PARAMS):
    if type_features == "pixels":
        return extraire_pixels(image)
    if type_features == "hog":
        return extraire_hog(image, hog_params)
    raise ValueError(f"Type de caractéristiques inconnu : {type_features}")


def charger_dataset(dossier="dataset"):
    """Parcourt dataset/participant_XX/geste/*.png.

    Toutes les sorties sont dans le même ordre : la ligne i de X_pixels et la
    ligne i de X_hog décrivent la même image.
    """
    images, y, participants, sessions, chemins = [], [], [], [], []
    for dossier_p in sorted(Path(dossier).glob("participant_*")):
        for geste in pp.GESTES:
            for chemin in sorted((dossier_p / geste).glob("*.png")):
                image = pp.charger_image(chemin)
                if image.shape != (64, 64):
                    raise ValueError(f"{chemin} n'est pas en 64 x 64 : {image.shape}")
                images.append(image)
                y.append(geste)
                participants.append(dossier_p.name)
                sessions.append(chemin.name.split("_")[0])
                chemins.append(str(chemin))
    if not images:
        raise SystemExit(f"Aucune image dans '{dossier}'. Lancer d'abord collect_data.py.")
    return {
        "images": np.array(images),
        "pixels": np.array([extraire_pixels(i) for i in images]),
        "hog": np.array([extraire_hog(i) for i in images]),
        "y": np.array(y),
        "participants": np.array(participants),
        "sessions": np.array(sessions),
        "chemins": np.array(chemins),
    }


if __name__ == "__main__":
    donnees = charger_dataset()
    print("X_pixels :", donnees["pixels"].shape)
    print("X_hog    :", donnees["hog"].shape)
    print("y        :", donnees["y"].shape)
    print("participants :", donnees["participants"].shape)

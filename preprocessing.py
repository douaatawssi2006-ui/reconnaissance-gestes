"""Chaîne de traitement commune : ROI -> silhouette normalisée 64 x 64 (étapes 1 à 7).

Ce module est utilisé par collect_data.py ET app.py : les images vues par le
modèle en temps réel subissent donc exactement le même traitement que le dataset.
"""
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

GESTES = ["fist", "one_finger", "two_fingers", "open_hand", "thumbs_up"]

# Réglages de la segmentation. À fixer AVANT la collecte, puis ne plus y toucher :
# si on les change, il faut recollecter le dataset.
PARAMS = {
    "seuil": 30,          # T : différence minimale avec l'arrière-plan
    "noyau_gauss": 5,     # filtre gaussien 3x3 ou 5x5
    "noyau_morpho": 3,    # ouverture puis fermeture, 3x3 ou 5x5
    "aire_min": 3000,     # en pixels ; en dessous : aucune main
    "aire_max": 0.85,     # fraction de la ROI ; au-dessus : fond à recalibrer
}

LARGEUR, HAUTEUR = 640, 480
TAILLE_ROI = 300
ROI_X1, ROI_Y1 = 320, 90      # coin haut gauche du rectangle
ROI_X2, ROI_Y2 = ROI_X1 + TAILLE_ROI, ROI_Y1 + TAILLE_ROI
TAILLE_SILHOUETTE = 64


@dataclass
class Resultat:
    """Toutes les images intermédiaires, utiles pour l'affichage et le rapport."""
    roi: np.ndarray
    difference: np.ndarray
    masque_brut: np.ndarray
    masque_propre: np.ndarray
    contour: Optional[np.ndarray] = None
    silhouette: Optional[np.ndarray] = None   # None = aucune main


# --- Étapes 1 et 2 : webcam et ROI -------------------------------------------
def ouvrir_camera(source="0"):
    """Ouvre une webcam (numéro) ou un fichier vidéo (chemin)."""
    if str(source).isdigit():
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        camera = cv2.VideoCapture(int(source), backend)
    else:
        camera = cv2.VideoCapture(str(source))
    if not camera.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la caméra '{source}'. "
                         "Essayer --source 1, ou fermer Teams/Zoom.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, LARGEUR)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HAUTEUR)
    return camera


def lire_frame(camera):
    """Renvoie une image 640 x 480 en miroir, ou None si la lecture échoue."""
    ok, frame = camera.read()
    if not ok or frame is None:
        return None
    if frame.shape[:2] != (HAUTEUR, LARGEUR):
        frame = cv2.resize(frame, (LARGEUR, HAUTEUR))
    return cv2.flip(frame, 1)


def extraire_roi(frame):
    """À appeler AVANT de dessiner sur la frame (d'où la copie)."""
    return frame[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2].copy()


# --- Étapes 3 et 4 : arrière-plan, différence, seuillage ---------------------
def pretraiter(roi, params=PARAMS):
    """Niveaux de gris + filtre gaussien. Même fonction pour le fond et la ROI."""
    gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    k = params["noyau_gauss"]
    return cv2.GaussianBlur(gris, (k, k), 0)


def segmenter(roi, fond, params=PARAMS):
    difference = cv2.absdiff(pretraiter(roi, params), fond)
    _, masque = cv2.threshold(difference, params["seuil"], 255, cv2.THRESH_BINARY)
    return difference, masque


# --- Étape 5 : morphologie ---------------------------------------------------
def nettoyer(masque, params=PARAMS):
    """Ouverture (retire le bruit) puis fermeture (comble les petits trous)."""
    k = params["noyau_morpho"]
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ouvert = cv2.morphologyEx(masque, cv2.MORPH_OPEN, noyau)
    return cv2.morphologyEx(ouvert, cv2.MORPH_CLOSE, noyau)


# --- Étape 6 : plus grand contour --------------------------------------------
def extraire_main(masque, params=PARAMS):
    """Renvoie (contour, silhouette recadrée), ou (None, None) sans main."""
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    contour = max(contours, key=cv2.contourArea)
    aire = cv2.contourArea(contour)
    if aire < params["aire_min"] or aire > params["aire_max"] * masque.size:
        return None, None
    # On redessine uniquement ce contour : les autres régions disparaissent.
    seule = np.zeros_like(masque)
    cv2.drawContours(seule, [contour], -1, 255, thickness=cv2.FILLED)
    x, y, l, h = cv2.boundingRect(contour)
    return contour, seule[y:y + h, x:x + l]


# --- Étape 7 : normalisation -------------------------------------------------
def normaliser(silhouette, taille=TAILLE_SILHOUETTE):
    """Redimensionne sans déformer puis centre sur un fond noir taille x taille."""
    h, l = silhouette.shape
    echelle = taille / max(h, l)
    nl = max(1, int(round(l * echelle)))
    nh = max(1, int(round(h * echelle)))
    petite = cv2.resize(silhouette, (nl, nh), interpolation=cv2.INTER_NEAREST)
    gauche, haut = (taille - nl) // 2, (taille - nh) // 2
    return cv2.copyMakeBorder(petite, haut, taille - nh - haut,
                              gauche, taille - nl - gauche,
                              cv2.BORDER_CONSTANT, value=0)


def traiter(roi, fond, params=PARAMS):
    """Chaîne complète. `fond` est l'arrière-plan déjà passé par pretraiter()."""
    difference, brut = segmenter(roi, fond, params)
    propre = nettoyer(brut, params)
    contour, silhouette = extraire_main(propre, params)
    if silhouette is not None:
        silhouette = normaliser(silhouette)
    return Resultat(roi, difference, brut, propre, contour, silhouette)


# --- Affichage et fichiers ---------------------------------------------------
def dessiner_roi(frame, contour=None):
    cv2.rectangle(frame, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), (255, 160, 0), 2)
    if contour is not None:
        cv2.drawContours(frame, [contour + np.array([ROI_X1, ROI_Y1])], -1, (0, 220, 0), 2)


def ecrire(frame, texte, ligne, couleur=(255, 255, 255)):
    """Texte lisible sur tout fond (cv2.putText n'accepte pas les accents)."""
    position = (10, 28 + 26 * ligne)
    for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):    # contour noir
        cv2.putText(frame, texte, (position[0] + dx, position[1] + dy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, texte, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, couleur, 1, cv2.LINE_AA)


def sauver_image(chemin, image):
    """cv2.imwrite échoue sous Windows si le chemin contient des accents."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    ok, tampon = cv2.imencode(".png", image)
    if not ok:
        raise IOError(f"Encodage impossible : {chemin}")
    tampon.tofile(str(chemin))


def charger_image(chemin, mode=cv2.IMREAD_GRAYSCALE):
    image = cv2.imdecode(np.fromfile(str(chemin), dtype=np.uint8), mode)
    if image is None:
        raise IOError(f"Image illisible : {chemin}")
    return image


def sauver_etapes(resultat, chemin, titre=""):
    """Planche des 6 étapes demandée à la fin de la partie 3."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    avec_contour = resultat.roi.copy()
    if resultat.contour is not None:
        cv2.drawContours(avec_contour, [resultat.contour], -1, (0, 220, 0), 2)
    vide = np.zeros((TAILLE_SILHOUETTE, TAILLE_SILHOUETTE), np.uint8)
    planches = [
        ("ROI originale", cv2.cvtColor(resultat.roi, cv2.COLOR_BGR2RGB)),
        ("Différence", resultat.difference),
        ("Masque avant morphologie", resultat.masque_brut),
        ("Masque après morphologie", resultat.masque_propre),
        ("Contour retenu", cv2.cvtColor(avec_contour, cv2.COLOR_BGR2RGB)),
        ("Silhouette 64 x 64" if resultat.silhouette is not None else "Aucune main",
         resultat.silhouette if resultat.silhouette is not None else vide),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(10, 7))
    for axe, (nom, image) in zip(axes.flat, planches):
        axe.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axe.set_title(nom)
        axe.axis("off")
    figure.suptitle(titre)
    figure.tight_layout()
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(chemin, dpi=130)
    plt.close(figure)

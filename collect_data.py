"""Collecte du dataset (étape 8).

Exemple : python collect_data.py --participant 1 --session 1

Touches : b = mémoriser le fond (ROI vide)   1..5 = choisir le geste
          espace = capture automatique on/off   s = une seule image
          c = planche des étapes pour le rapport   q = quitter
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import preprocessing as pp

DIFFERENCE_MIN = 0.02   # 2 % de pixels différents, sinon image jugée identique
INTERVALLE = 0.4        # secondes entre deux captures automatiques


def trop_semblable(silhouette, precedente):
    if precedente is None:
        return False
    return np.mean(silhouette != precedente) < DIFFERENCE_MIN


def main():
    parser = argparse.ArgumentParser(description="Collecte des silhouettes")
    parser.add_argument("--participant", type=int, required=True, help="1, 2 ou 3")
    parser.add_argument("--session", type=int, required=True, help="1, 2, ...")
    parser.add_argument("--objectif", type=int, default=25, help="images par geste et par session")
    parser.add_argument("--source", default="0", help="numéro de webcam ou fichier vidéo")
    parser.add_argument("--dataset", default="dataset")
    args = parser.parse_args()

    racine = Path(args.dataset) / f"participant_{args.participant:02d}"
    prefixe = f"s{args.session:02d}_"
    for geste in pp.GESTES:
        (racine / geste).mkdir(parents=True, exist_ok=True)

    def compter(geste):
        return len(list((racine / geste).glob(prefixe + "*.png")))

    camera = pp.ouvrir_camera(args.source)
    fond, fond_couleur, indice, auto = None, None, 0, False
    derniere, dernier_temps, message = None, 0.0, "Retirer la main puis appuyer sur b"
    try:
        while True:
            frame = pp.lire_frame(camera)
            if frame is None:
                print("Fin du flux ou image non acquise.")
                break
            roi = pp.extraire_roi(frame)
            geste = pp.GESTES[indice]
            resultat = pp.traiter(roi, fond) if fond is not None else None

            touche = cv2.waitKey(1) & 0xFF
            if touche == ord("q"):
                break
            if touche == ord("b"):
                fond, fond_couleur = pp.pretraiter(roi), roi
                auto, message = False, "Fond memorise"
                resultat = None
            elif ord("1") <= touche <= ord("5"):
                indice, auto, derniere = touche - ord("1"), False, None
                geste, message = pp.GESTES[indice], "Geste change"
            elif touche == ord(" ") and fond is not None:
                auto = not auto
                message = "Capture auto : bougez la main" if auto else "Capture en pause"
            elif touche == ord("c") and resultat is not None:
                nom = f"p{args.participant:02d}_{prefixe}{geste}_{time.time_ns()}"
                pp.sauver_etapes(resultat, f"captures/etapes_{nom}.png", geste)
                # Images brutes conservées pour comparer les seuils ensuite.
                pp.sauver_image(f"captures/brut/{nom}_roi.png", roi)
                pp.sauver_image(f"captures/brut/{nom}_fond.png", fond_couleur)
                message = "Planche enregistree dans captures/"

            maintenant = time.time()
            demande = touche == ord("s") or (auto and maintenant - dernier_temps > INTERVALLE)
            if demande and resultat is not None:
                if resultat.silhouette is None:
                    message = "Aucune main : rien d'enregistre"
                elif trop_semblable(resultat.silhouette, derniere):
                    message = "Trop semblable : bougez la main"
                else:
                    nom = f"{prefixe}{geste}_{time.time_ns()}.png"
                    pp.sauver_image(racine / geste / nom, resultat.silhouette)
                    derniere, dernier_temps = resultat.silhouette, maintenant
                    message = "Image enregistree"
                    if compter(geste) >= args.objectif and auto:
                        auto, message = False, "Objectif atteint : geste suivant"

            pp.dessiner_roi(frame, resultat.contour if resultat else None)
            pp.ecrire(frame, f"Participant {args.participant:02d}  session {args.session:02d}", 0)
            pp.ecrire(frame, f"Geste {indice + 1} : {geste}  {compter(geste)}/{args.objectif}", 1, (0, 255, 255))
            pp.ecrire(frame, message, 2, (0, 255, 0) if auto else (255, 255, 255))
            cv2.imshow("Collecte", frame)
            if resultat is not None:
                cv2.imshow("Masque", resultat.masque_propre)
                if resultat.silhouette is not None:
                    cv2.imshow("Silhouette", cv2.resize(resultat.silhouette, (256, 256),
                                                        interpolation=cv2.INTER_NEAREST))
    finally:
        camera.release()
        cv2.destroyAllWindows()
    for geste in pp.GESTES:
        print(f"{geste:12s} : {compter(geste)} images (session {args.session})")


if __name__ == "__main__":
    main()

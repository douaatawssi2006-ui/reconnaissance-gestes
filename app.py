"""Diaporama commandé par gestes (étapes 16 à 18) et essais du système (partie 8).

Exemple : python app.py --participant participant_03 --condition normal

Touches : b = mémoriser le fond (ROI vide)   c = capture pour le rapport   q = quitter
          1..5 = essai chronométré du geste n   0 = essai sans main

Mettre ses propres images dans images/ ; sinon des diapositives sont générées.
"""
import argparse
import csv
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np

import features as ft
import preprocessing as pp

AUCUNE_MAIN = "aucune_main"
DUREE_ESSAI = 3.0   # secondes


class Stabilisateur:
    """Vote majoritaire sur les cinq dernières prédictions (étape 17)."""

    def __init__(self, taille=5, minimum=3):
        self.historique = deque(maxlen=taille)
        self.minimum = minimum

    def ajouter(self, geste):
        self.historique.append(geste)
        if len(self.historique) < self.historique.maxlen:
            return None
        classe, nombre = Counter(self.historique).most_common(1)[0]
        return classe if nombre >= self.minimum else None

    def reinitialiser(self):
        self.historique.clear()


class Declencheur:
    """Une seule commande par nouveau geste ; retirer la main réarme (étape 18)."""

    def __init__(self):
        self.dernier = None

    def confirmer(self, geste):
        if geste is None or geste == self.dernier:
            return False
        self.dernier = geste
        return True

    def rearmer(self):
        self.dernier = None


class Diaporama:
    TAILLE = (640, 480)

    def __init__(self, dossier="images", delai=2.0):
        chemins = [c for c in sorted(Path(dossier).glob("*"))
                   if c.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")]
        self.images = [self._cadrer(pp.charger_image(c, cv2.IMREAD_COLOR)) for c in chemins]
        if not self.images:
            self.images = [self._generer(i) for i in range(6)]
        self.position, self.lecture, self.delai = 0, False, delai
        self.dernier_passage = time.time()
        self.selection, self.valides = None, set()
        self.message = "En pause"

    def _cadrer(self, image):
        l, h = self.TAILLE
        echelle = min(l / image.shape[1], h / image.shape[0])
        image = cv2.resize(image, (max(1, int(image.shape[1] * echelle)),
                                   max(1, int(image.shape[0] * echelle))))
        toile = np.zeros((h, l, 3), np.uint8)
        y, x = (h - image.shape[0]) // 2, (l - image.shape[1]) // 2
        toile[y:y + image.shape[0], x:x + image.shape[1]] = image
        return toile

    def _generer(self, i):
        l, h = self.TAILLE
        image = np.full((h, l, 3), 60, np.uint8)
        image[:, :, i % 3] = 130 + 15 * i
        cv2.putText(image, f"Image {i + 1}", (190, 260), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,) * 3, 3)
        return image

    def suivant(self):
        self.position = (self.position + 1) % len(self.images)
        self.dernier_passage = time.time()

    def commander(self, geste):
        if geste == "fist":
            self.lecture, self.message = False, "Pause"
        elif geste == "open_hand":
            self.lecture, self.message = True, "Lecture"
            self.dernier_passage = time.time()
        elif geste == "two_fingers":
            self.suivant()
            self.message = "Suivant"
        elif geste == "one_finger":
            self.selection = self.position
            self.message = f"Image {self.position + 1} selectionnee"
        elif geste == "thumbs_up":
            if self.selection is None:
                self.message = "Rien a valider : selectionner d'abord"
            else:
                self.valides.add(self.selection)
                self.message = f"Image {self.selection + 1} validee"
                self.selection = None

    def afficher(self):
        if self.lecture and time.time() - self.dernier_passage > self.delai:
            self.suivant()
        image = self.images[self.position].copy()
        if self.position == self.selection:
            cv2.rectangle(image, (4, 4), (635, 475), (0, 255, 255), 6)
        pp.ecrire(image, f"{self.position + 1}/{len(self.images)}  {self.message}", 0)
        if self.position in self.valides:
            pp.ecrire(image, "VALIDEE", 1, (0, 255, 0))
        cv2.imshow("Diaporama", image)


def enregistrer_essai(ligne, chemin="resultats/essais.csv"):
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    nouveau = not chemin.exists()
    with open(chemin, "a", encoding="utf-8", newline="") as f:
        redacteur = csv.DictWriter(f, fieldnames=list(ligne))
        if nouveau:
            redacteur.writeheader()
        redacteur.writerow(ligne)


def main():
    parser = argparse.ArgumentParser(description="Application temps réel")
    parser.add_argument("--modele", default="models/final.joblib")
    parser.add_argument("--source", default="0")
    parser.add_argument("--images", default="images")
    parser.add_argument("--participant", default="inconnu", help="noté dans les essais")
    parser.add_argument("--condition", default="normal",
                        help="normal, rotation, distance, eclairage, nouveau_fond...")
    args = parser.parse_args()

    if not Path(args.modele).exists():
        raise SystemExit(f"{args.modele} introuvable : lancer d'abord train.py.")
    paquet = joblib.load(args.modele)
    params = paquet["params_segmentation"]   # les mêmes réglages qu'à la collecte
    diaporama = Diaporama(args.images)
    stabilisateur, declencheur = Stabilisateur(), Declencheur()

    camera = pp.ouvrir_camera(args.source)
    fond, essai, message_essai = None, None, ""
    fps, nb_frames, debut, precedent = 0.0, 0, time.perf_counter(), time.perf_counter()
    try:
        while True:
            frame = pp.lire_frame(camera)
            if frame is None:
                print("Fin du flux ou image non acquise.")
                break
            roi = pp.extraire_roi(frame)
            touche = cv2.waitKey(1) & 0xFF
            if touche == ord("q"):
                break
            if touche == ord("b"):
                fond = pp.pretraiter(roi, params)
                stabilisateur.reinitialiser()
                declencheur.rearmer()

            resultat, etat, texte = None, None, "Retirer la main puis appuyer sur b"
            if fond is not None:
                resultat = pp.traiter(roi, fond, params)
                if resultat.silhouette is None:
                    # Pas de main : le classificateur n'est pas appelé.
                    stabilisateur.reinitialiser()
                    declencheur.rearmer()
                    etat, texte = AUCUNE_MAIN, "Aucune main"
                else:
                    vecteur = ft.extraire(resultat.silhouette, paquet["features"], paquet["hog_params"])
                    prediction = paquet["modele"].predict(vecteur.reshape(1, -1))[0]
                    etat = stabilisateur.ajouter(prediction)
                    texte = f"Geste : {etat}" if etat else "Geste : ..."
                    if declencheur.confirmer(etat):
                        diaporama.commander(etat)

            # Essais de la partie 8 : l'état affiché à la fin du délai est noté.
            if fond is not None and essai is None and ord("0") <= touche <= ord("5"):
                n = touche - ord("0")
                essai = (AUCUNE_MAIN if n == 0 else pp.GESTES[n - 1], time.time() + DUREE_ESSAI)
                stabilisateur.reinitialiser()
            if essai is not None:
                attendu, fin = essai
                message_essai = f"Essai {attendu} : {max(0, fin - time.time()):.1f} s"
                if time.time() >= fin:
                    reconnu = etat or "incertain"
                    enregistrer_essai({
                        "date": datetime.now().isoformat(timespec="seconds"),
                        "participant": args.participant, "condition": args.condition,
                        "attendu": attendu, "reconnu": reconnu, "fps": f"{fps:.1f}"})
                    message_essai = f"{attendu} -> {reconnu} : {'OK' if attendu == reconnu else 'ERREUR'}"
                    essai = None

            nb_frames += 1
            maintenant = time.perf_counter()
            instantane = 1.0 / max(maintenant - precedent, 1e-6)
            fps = instantane if nb_frames <= 2 else 0.9 * fps + 0.1 * instantane
            precedent = maintenant

            pp.dessiner_roi(frame, resultat.contour if resultat else None)
            pp.ecrire(frame, texte, 0, (0, 255, 255))
            pp.ecrire(frame, f"FPS : {fps:.1f}", 1)
            pp.ecrire(frame, message_essai, 2, (0, 255, 0))
            cv2.imshow("Reconnaissance", frame)
            if resultat is not None:
                cv2.imshow("ROI et masque", np.hstack(
                    [roi, cv2.cvtColor(resultat.masque_propre, cv2.COLOR_GRAY2BGR)]))
            diaporama.afficher()

            if touche == ord("c") and resultat is not None:
                nom = f"{etat or 'incertain'}_{time.time_ns()}"
                pp.sauver_image(f"captures/app_{nom}.png", frame)
                pp.sauver_etapes(resultat, f"captures/app_{nom}_etapes.png", etat or "incertain")
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"FPS moyen : {nb_frames / (time.perf_counter() - debut):.1f} sur {nb_frames} images")


if __name__ == "__main__":
    main()

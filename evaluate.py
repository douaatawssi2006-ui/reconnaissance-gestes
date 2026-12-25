"""Évaluation sur le participant de test (étape 15) et bilan des essais réels (partie 8).

python evaluate.py          -> tableau, matrices de confusion, images mal classées
python evaluate.py --essais -> bilan de resultats/essais.csv (rempli par app.py)
"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             precision_recall_fscore_support)

import features as ft
import preprocessing as pp
from train import PARTICIPANT_TEST


def predire(paquet, image):
    vecteur = ft.extraire(image, paquet["features"], paquet["hog_params"])
    return paquet["modele"].predict(vecteur.reshape(1, -1))[0]


def evaluer(paquet, images, y):
    """Prédit image par image ; le temps inclut extraction + prédiction."""
    for image in images[:10]:      # mise en route, non chronométrée
        predire(paquet, image)
    debut = time.perf_counter()
    predictions = np.array([predire(paquet, image) for image in images])
    temps_ms = 1000 * (time.perf_counter() - debut) / len(images)
    precision, rappel, f1, _ = precision_recall_fscore_support(
        y, predictions, labels=pp.GESTES, average="macro", zero_division=0)
    return predictions, {"accuracy": accuracy_score(y, predictions), "precision": precision,
                         "rappel": rappel, "f1": f1, "temps_ms": temps_ms}


def figure_erreurs(images, y, predictions, nom, chemin, maximum=10):
    faux = np.flatnonzero(y != predictions)
    if len(faux) == 0:
        return
    choix = faux[np.linspace(0, len(faux) - 1, min(maximum, len(faux))).astype(int)]
    figure, axes = plt.subplots(2, 5, figsize=(12, 5.5))
    for axe in axes.flat:
        axe.axis("off")
    for axe, i in zip(axes.flat, choix):
        axe.imshow(images[i], cmap="gray", interpolation="nearest")
        axe.set_title(f"vrai : {y[i]}\nprédit : {predictions[i]}", fontsize=9)
    figure.suptitle(f"{nom} : {len(faux)} erreurs sur {len(y)} images")
    figure.tight_layout()
    figure.savefig(chemin, dpi=130)
    plt.close(figure)


def evaluer_modeles(args):
    donnees = ft.charger_dataset(args.dataset)
    test = donnees["participants"] == PARTICIPANT_TEST
    if not test.any():
        raise SystemExit(f"Aucune image pour {PARTICIPANT_TEST}.")
    images, y = donnees["images"][test], donnees["y"][test]
    sortie = Path(args.resultats)
    sortie.mkdir(parents=True, exist_ok=True)

    lignes = []
    figure, axes = plt.subplots(2, 2, figsize=(13, 12))
    for axe, nom in zip(axes.flat, ["M1", "M2", "M3", "M4"]):
        paquet = joblib.load(Path(args.modeles) / f"{nom}.joblib")
        predictions, mesures = evaluer(paquet, images, y)
        titre = f"{nom} : {paquet['features']} + {paquet['classifieur']}"
        lignes.append((titre, mesures))
        ConfusionMatrixDisplay.from_predictions(
            y, predictions, labels=pp.GESTES, ax=axe, cmap="Blues",
            colorbar=False, xticks_rotation=30)
        axe.set_title(titre)
        axe.set_xlabel("Geste prédit")
        axe.set_ylabel("Geste réel")
        figure_erreurs(images, y, predictions, titre, sortie / f"erreurs_{nom}.png")
    figure.tight_layout()
    figure.savefig(sortie / "matrices_confusion.png", dpi=130)
    plt.close(figure)

    final = joblib.load(Path(args.modeles) / "final.joblib")
    if final["params_modele"] != "configuration fixe":
        _, mesures = evaluer(final, images, y)
        lignes.append((f"Final : {final['nom']} {final['params_modele']}", mesures))

    texte = ["| Modèle | Accuracy | Précision macro | Rappel macro | F1 macro | Temps (ms/image) |",
             "|---|---|---|---|---|---|"]
    for titre, m in lignes:
        texte.append(f"| {titre} | {m['accuracy']:.3f} | {m['precision']:.3f} | "
                     f"{m['rappel']:.3f} | {m['f1']:.3f} | {m['temps_ms']:.2f} |")
    print(f"Test : {PARTICIPANT_TEST}, {len(y)} images\n" + "\n".join(texte))
    (sortie / "comparaison.md").write_text("\n".join(texte) + "\n", encoding="utf-8")
    print(f"Figures et tableau dans {sortie}/")


def bilan_essais(args):
    chemin = Path(args.resultats) / "essais.csv"
    if not chemin.exists():
        raise SystemExit("Aucun essai enregistré : voir les touches 0 à 5 de app.py.")
    with open(chemin, encoding="utf-8", newline="") as f:
        essais = list(csv.DictReader(f))
    for colonne in ("participant", "condition", "attendu"):
        groupes = defaultdict(list)
        for essai in essais:
            groupes[essai[colonne]].append(essai["attendu"] == essai["reconnu"])
        print(f"\nPar {colonne} :")
        for nom, justes in sorted(groupes.items()):
            print(f"  {nom:20s} {sum(justes)}/{len(justes)}  ({100 * np.mean(justes):.0f} %)")
    justes = [e["attendu"] == e["reconnu"] for e in essais]
    print(f"\nTotal : {sum(justes)}/{len(justes)}  FPS moyen : "
          f"{np.mean([float(e['fps']) for e in essais]):.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évaluation")
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--modeles", default="models")
    parser.add_argument("--resultats", default="resultats")
    parser.add_argument("--essais", action="store_true", help="bilan des essais temps réel")
    arguments = parser.parse_args()
    bilan_essais(arguments) if arguments.essais else evaluer_modeles(arguments)

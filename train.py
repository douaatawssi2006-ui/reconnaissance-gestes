"""Entraînement des quatre modèles (étapes 13 et 14).

python train.py            -> M1 à M4 en configuration fixe, modèle final = M4
python train.py --valider  -> choisit le modèle final sur une session de validation
                              prise dans les participants d'entraînement

Le participant de test n'est jamais utilisé ici.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

import features as ft
import preprocessing as pp

PARTICIPANT_TEST = "participant_03"


def creer_knn(n_neighbors=5):
    return KNeighborsClassifier(n_neighbors=n_neighbors)


def creer_svm(C=10, gamma="scale"):
    return SVC(kernel="rbf", C=C, gamma=gamma)


MODELES = {
    "M1": ("pixels", "k-NN", creer_knn),
    "M2": ("pixels", "SVM", creer_svm),
    "M3": ("hog", "k-NN", creer_knn),
    "M4": ("hog", "SVM", creer_svm),
}

# La configuration de départ vient en premier : à égalité de score, elle est gardée.
GRILLES = {
    "k-NN": [{"n_neighbors": k} for k in (5, 3, 7, 9, 1)],
    "SVM": [{"C": c, "gamma": g} for c in (10, 1, 100) for g in ("scale", 0.001, 0.01)],
}


def sauver(nom, modele, chemin, params):
    """Le fichier contient tout ce qu'il faut pour refaire l'inférence à l'identique."""
    type_features, classifieur, _ = MODELES[nom]
    joblib.dump({
        "nom": nom,
        "classifieur": classifieur,
        "params_modele": params,
        "modele": modele,
        "features": type_features,
        "hog_params": ft.HOG_PARAMS,
        "params_segmentation": pp.PARAMS,
        "gestes": pp.GESTES,
    }, chemin)


def selectionner(donnees, train, session_validation):
    """Renvoie le (nom, paramètres) au meilleur F1 macro sur la validation."""
    validation = train & (donnees["sessions"] == session_validation)
    apprentissage = train & ~validation
    if not validation.any() or not apprentissage.any():
        raise SystemExit(f"Session de validation '{session_validation}' inutilisable. "
                         f"Sessions trouvées : {', '.join(sorted(set(donnees['sessions'][train])))}")
    meilleur = (-1.0, None, None)
    y = donnees["y"]
    for nom, (type_features, classifieur, creer) in reversed(MODELES.items()):
        X = donnees[type_features]
        for params in GRILLES[classifieur]:
            modele = creer(**params).fit(X[apprentissage], y[apprentissage])
            f1 = f1_score(y[validation], modele.predict(X[validation]), average="macro")
            print(f"  {nom} {params} : F1 validation = {f1:.3f}")
            if f1 > meilleur[0]:
                meilleur = (f1, nom, params)
    return meilleur[1], meilleur[2]


def main():
    parser = argparse.ArgumentParser(description="Entraînement M1 à M4")
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--modeles", default="models")
    parser.add_argument("--valider", action="store_true", help="régler les paramètres")
    parser.add_argument("--session-validation", default="s02")
    args = parser.parse_args()

    donnees = ft.charger_dataset(args.dataset)
    train = donnees["participants"] != PARTICIPANT_TEST
    if not train.any():
        raise SystemExit("Aucune image d'entraînement (participants 01 et 02).")
    print("Entraînement :", ", ".join(sorted(set(donnees["participants"][train]))), "-", train.sum(), "images")
    for geste in pp.GESTES:
        print(f"  {geste:12s} {np.sum(donnees['y'][train] == geste)}")

    dossier = Path(args.modeles)
    dossier.mkdir(parents=True, exist_ok=True)
    y = donnees["y"][train]
    for nom, (type_features, classifieur, creer) in MODELES.items():
        modele = creer().fit(donnees[type_features][train], y)
        sauver(nom, modele, dossier / f"{nom}.joblib", "configuration fixe")
        print(f"{nom} ({type_features} + {classifieur}) entraîné")

    nom, params = "M4", {}
    if args.valider:
        nom, params = selectionner(donnees, train, args.session_validation)
    # Réentraînement sur tout l'ensemble d'entraînement.
    type_features, _, creer = MODELES[nom]
    final = creer(**params).fit(donnees[type_features][train], y)
    sauver(nom, final, dossier / "final.joblib", params or "configuration fixe")
    print(f"Modèle final : {nom} {params or '(configuration fixe)'} -> {dossier / 'final.joblib'}")


if __name__ == "__main__":
    main()

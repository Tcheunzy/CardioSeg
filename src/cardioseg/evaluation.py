from pathlib import Path

import numpy as np
import pandas as pd

from cardioseg.inference import keep_largest_component
from cardioseg.io import read_info
from cardioseg.biomarkers import summarize_patient, add_derived_columns

CLASSES = {1: "vd", 2: "myo", 3: "vg"}


def dice_3d(pred, gt, classe):
    """Dice 3D entre un masque prédit et un masque vrai, pour une classe.

    Reçoit : deux masques (H, W, Z) d'entiers 0 à 3, et la classe (1, 2 ou 3).
    Renvoie : un float entre 0 et 1 (1.0 si la classe est absente des deux).
    """
    p = pred == classe
    g = gt == classe
    intersection = (p & g).sum()
    somme = p.sum() + g.sum()
    if somme == 0:
        return 1.0
    return float(2 * intersection / somme)

def evaluate_oof(folds_df, preproc_dir, oof_dir):
    """Dice 3D par patient, phase et classe, sur les prédictions out-of-fold.

    Reçoit : le tableau des plis (id, groupe, fold), le dossier des données
             prétraitées (vrais masques) et le dossier des prédictions OOF.
    Renvoie : un DataFrame, une ligne par patient, 6 colonnes de Dice.
    Le VG prédit est nettoyé (plus grande composante connexe) avant calcul.
    """
    lignes = []

    for _, row in folds_df.iterrows():
        pid = row["id"]
        vrai = np.load(Path(preproc_dir) / f"{pid}.npz")
        pred = np.load(Path(oof_dir) / f"{pid}.npz")

        ligne = {"id": pid, "groupe": row["groupe"], "fold": row["fold"]}

        for phase in ["ed", "es"]:
            masque_pred = keep_largest_component(pred[f"pred_{phase}"], classes=(3,))
            masque_vrai = vrai[f"gt_{phase}"]

            for classe, nom in CLASSES.items():
                ligne[f"dice_{nom}_{phase}"] = dice_3d(masque_pred, masque_vrai, classe)

        lignes.append(ligne)

    return pd.DataFrame(lignes)

def summarize_oof(folds_df, raw_dir, preproc_dir, oof_dir, source="pred"):
    """Biomarqueurs des 100 patients, calculés à la résolution prétraitée.

    Reçoit : le tableau des plis (id), le dossier brut (Info.cfg),
             le dossier prétraité (images, vrais masques, spacing),
             le dossier des prédictions OOF, et source = "gt" ou "pred".
    Renvoie : un DataFrame, une ligne par patient, avec les biomarqueurs
              et les colonnes dérivées (indexation par la surface corporelle).
    """
    if source not in ("gt", "pred"):
        raise ValueError("source doit valoir 'gt' ou 'pred'")

    lignes = []
    for pid in folds_df["id"]:
        vrai = np.load(Path(preproc_dir) / f"{pid}.npz")

        # Choix des masques : experts ou prédits (VG nettoyé)
        if source == "pred":
            pred = np.load(Path(oof_dir) / f"{pid}.npz")
            masque_ed = keep_largest_component(pred["pred_ed"], classes=(3,))
            masque_es = keep_largest_component(pred["pred_es"], classes=(3,))
        else:
            masque_ed = vrai["gt_ed"]
            masque_es = vrai["gt_es"]

        # Même dictionnaire que load_patient : mais remplacement des masque part les masques prédis
        patient = {
            "id": pid,
            "info": read_info(Path(raw_dir) / pid),
            "image_ed": vrai["image_ed"],
            "gt_ed": masque_ed,
            "image_es": vrai["image_es"],
            "gt_es": masque_es,
            "spacing": tuple(float(v) for v in vrai["spacing"]),
        }
        lignes.append(summarize_patient(patient))

    return add_derived_columns(pd.DataFrame(lignes))
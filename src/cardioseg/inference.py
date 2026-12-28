# src/cardioseg/inference.py
import math
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation, label

from cardioseg.train import build_model


def predict_volume(model, volume, device):
    """Segmente un volume prétraité coupe par coupe.

    Reçoit : le modèle entraîné, un volume (H, W, Z) normalisé, le device.
    Renvoie : le masque prédit (H, W, Z) en uint8, valeurs 0 à 3.
    """
    # 1. Mode évaluation
    model.eval()

    # 2. Préparer l'entrée : (H, W, Z) -> (Z, 1, H, W)
    x = torch.from_numpy(volume).float()   # tableau numpy -> tenseur float32
    x = x.permute(2, 0, 1)                 # (H, W, Z) -> (Z, H, W) : les coupes en premier
    x = x.unsqueeze(1)                     # (Z, H, W) -> (Z, 1, H, W) : ajout du canal
    x = x.to(device)                       # sur le même device que le modèle

    # 3. Prédiction sans calcul de gradient
    with torch.no_grad():
        logits = model(x)                  # (Z, 4, H, W) : 4 scores par pixel

    # 4. Une classe par pixel : la plus probable
    pred = logits.argmax(dim=1)            # (Z, H, W), valeurs 0 à 3

    # 5. Retour en numpy, coupes remises en dernier
    pred = pred.cpu().numpy()              # GPU -> CPU -> numpy
    pred = np.transpose(pred, (1, 2, 0))   # (Z, H, W) -> (H, W, Z)

    # 6. Entiers, comme gt_ed
    return pred.astype(np.uint8)

def predict_oof(folds_df, preproc_dir, models_dir, output_dir, device):
    """Prédit les masques ED et ES de chaque patient avec le modèle
    du pli où il était en validation (prédictions out-of-fold).

    Reçoit : le tableau des plis (colonnes id, fold), les dossiers des
             données prétraitées, des modèles et de sortie, le device.
    Produit : un fichier {pid}.npz par patient (pred_ed, pred_es) dans output_dir.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Boucle extérieure : un modèle par pli, chargé une seule fois
    for fold in sorted(folds_df["fold"].unique()):
        model = build_model().to(device)
        chemin_modele = Path(models_dir) / f"unet_fold{fold}.pt"
        model.load_state_dict(torch.load(chemin_modele, map_location=device))

        # Les patients de validation de ce pli
        ids_val = folds_df.loc[folds_df["fold"] == fold, "id"]

        # Boucle intérieure : chaque patient de validation
        for pid in ids_val:
            donnees = np.load(Path(preproc_dir) / f"{pid}.npz")

            pred_ed = predict_volume(model, donnees["image_ed"], device)
            pred_es = predict_volume(model, donnees["image_es"], device)

            np.savez_compressed(output_dir / f"{pid}.npz",
                                pred_ed=pred_ed, pred_es=pred_es)

        print(f"Pli {fold} : {len(ids_val)} patients prédits")

def keep_largest_component(mask, classes=(3,)):
    """Pour chaque classe, ne garde que la plus grande composante connexe 3D.

    Reçoit : un masque (H, W, Z) d'entiers 0 à 3.
    Renvoie : un masque nettoyé de même forme ; les petits blocs isolés passent à 0.
    """
    mask_nettoye = mask.copy()

    for classe in classes:
        binaire = mask == classe              # True là où il y a cette classe

        if not binaire.any():                 # classe absente : rien à faire
            continue

        etiquettes, n = label(binaire)        # numérote chaque bloc : 1, 2, 3...
        if n <= 1:                            # un seul bloc : déjà propre
            continue

        tailles = np.bincount(etiquettes.ravel())   # nombre de pixels par numéro
        tailles[0] = 0                              # le fond n'est jamais choisi
        plus_grand = tailles.argmax()               # numéro du plus gros bloc

        a_effacer = binaire & (etiquettes != plus_grand)   # classe, mais pas le gros bloc
        mask_nettoye[a_effacer] = 0

    return mask_nettoye

def load_models(models_dir, device, n_folds=5):
    """Charge les U-Net des n plis, prêts pour l'inférence.

    Reçoit : le dossier des modèles, le device, le nombre de plis.
    Renvoie : une liste de n modèles en mode évaluation.
    """
    models = []
    for fold in range(n_folds):
        model = build_model().to(device)
        chemin = Path(models_dir) / f"unet_fold{fold}.pt"
        model.load_state_dict(torch.load(chemin, map_location=device))
        model.eval()
        models.append(model)
    return models

def predict_ensemble(models, volume, device):
    """Segmente un volume avec un ensemble de modèles.

    Reçoit : une liste de modèles, un volume prétraité (H, W, Z), le device.
    Renvoie : le masque (H, W, Z) en uint8 (0 à 3), et la carte d'incertitude
              (H, W, Z) en float32, entre 0 (certain) et 1 (hésitation totale).
    """
    # 1. Préparer l'entrée : identique à predict_volume
    x = torch.from_numpy(volume).float()
    x = x.permute(2, 0, 1).unsqueeze(1).to(device)     # (Z, 1, H, W)

    # 2. Additionner les probabilités des modèles
    somme = None
    with torch.no_grad():
        for model in models:
            model.eval()
            logits = model(x)                           # (Z, 4, H, W) : scores bruts
            probas = torch.softmax(logits, dim=1)       # (Z, 4, H, W) : somme = 1 par pixel
            somme = probas if somme is None else somme + probas

    # 3. Probabilité moyenne de l'ensemble
    p = somme / len(models)                             # (Z, 4, H, W)

    # 4. Le masque : la classe la plus probable selon l'ensemble
    masque = p.argmax(dim=1)                            # (Z, H, W)

    # 5. L'incertitude : entropie de la probabilité moyenne, ramenée entre 0 et 1
    entropie = -(p * torch.log(p.clamp(min=1e-8))).sum(dim=1)   # (Z, H, W)
    incertitude = entropie / math.log(p.shape[1])                # divisé par log(4)

    # 6. Retour en numpy, coupes en dernier
    masque = masque.cpu().numpy().transpose(1, 2, 0).astype(np.uint8)
    incertitude = incertitude.cpu().numpy().transpose(1, 2, 0).astype(np.float32)
    return masque, incertitude

def predict_test(models, preproc_dir, output_dir, device):
    """Prédit les masques et l'incertitude de chaque patient avec l'ensemble.

    Reçoit : la liste des modèles (load_models), le dossier prétraité du test,
             le dossier de sortie, le device.
    Produit : un fichier {pid}.npz par patient dans output_dir, avec
              pred_ed, pred_es (masques) et incert_ed, incert_es (incertitude).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fichiers = sorted(Path(preproc_dir).glob("patient*.npz"))
    for f in fichiers:
        pid = f.stem                                   # "patient101.npz" -> "patient101"
        donnees = np.load(f)

        pred_ed, incert_ed = predict_ensemble(models, donnees["image_ed"], device)
        pred_es, incert_es = predict_ensemble(models, donnees["image_es"], device)

        np.savez_compressed(output_dir / f"{pid}.npz",
                            pred_ed=pred_ed, pred_es=pred_es,
                            incert_ed=incert_ed, incert_es=incert_es)

    print(f"{len(fichiers)} patients prédits")

def uncertainty_score(masque, incertitude):
    """Score d'incertitude d'un volume : moyenne de la carte sur la région du cœur.

    Reçoit : le masque prédit (H, W, Z) et la carte d'incertitude (H, W, Z).
    Renvoie : un float entre 0 et 1 (nan si aucun cœur n'est prédit).
    """
    coeur = binary_dilation(masque > 0, iterations=2)   # cœur + 2 pixels autour
    if not coeur.any():
        return float("nan")
    return float(incertitude[coeur].mean())
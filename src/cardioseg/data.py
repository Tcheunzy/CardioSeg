import numpy as np
import torch
from monai.transforms import (
    Compose,
    RandAdjustContrastd,
    RandGaussianNoised,
    RandRotated,
    RandZoomd,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset


def make_folds(df, n_splits=5, seed=42):
    """La fonction reçoit un df et renvoit un df contenant id, groupe et la colonne fold contenant le numéroe du pli de validation de l'echantillon.
    Fonction d'assignation prè-training des différents échantillons à leur numéro dans les plis d'entrainement et dans la validation.
    """
    df_copy = df[["id", "groupe"]].copy()
    df_copy["fold"] = -1
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    col_fold = df_copy.columns.get_loc("fold")    # position de la colonne "fold"
    for numero_pli, (_pos_train, pos_val) in enumerate(skf.split(df_copy, df_copy["groupe"])):
        df_copy.iloc[pos_val, col_fold] = numero_pli
    return df_copy



class CardiacSliceDataset(Dataset):
    """(docstring inchangée, avec en plus :)
        transform: transformation MONAI optionnelle (augmentations), ou None.
    """

    def __init__(self, preproc_dir, patient_ids, transform=None):
        self.transform = transform
        self.volumes = {}   # {id: {"image_ed": ..., "gt_ed": ..., "image_es": ..., "gt_es": ...}}
        self.index = []     # table de correspondance : position -> (id, phase, coupe)
        
        for pid in patient_ids:
            # Étape A : charger le fichier du patient et ranger ses 4 volumes
            donnees = np.load(preproc_dir / f"{pid}.npz")
            self.volumes[pid] = {
                "image_ed": donnees["image_ed"],
                "gt_ed": donnees["gt_ed"],
                "image_es": donnees["image_es"],
                "gt_es": donnees["gt_es"],
                }
        
                    # Étape B : une entrée par coupe, pour ED puis ES
            nb_coupes = donnees["image_ed"].shape[2]
            for phase in ["ed", "es"]:
                for k in range(nb_coupes):
                    self.index.append((pid, phase, k))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        pid, phase, k = self.index[i]
        vols = self.volumes[pid]
        image = vols[f"image_{phase}"][:, :, k]
        masque = vols[f"gt_{phase}"][:, :, k]

        image = torch.from_numpy(image).unsqueeze(0).float()   # (1, H, W)
        masque = torch.from_numpy(masque).unsqueeze(0).float() # (1, H, W) pour MONAI

        if self.transform is not None:
            sortie = self.transform({"image": image, "label": masque})
            image, masque = sortie["image"], sortie["label"]

        masque = masque.squeeze(0).long()                      # (H, W), entiers
        return image, masque


def get_train_transforms():
    """Augmentations aléatoires appliquées aux coupes d'entraînement.

    Returns:
        une transformation MONAI qui prend et renvoie un dictionnaire
        {"image": (1, H, W), "label": (1, H, W)}.
    """
    return Compose([
        # Géométriques : image ET masque, avec le même tirage
        RandRotated(keys=["image", "label"], range_x=0.26, prob=0.5,
                    mode=("bilinear", "nearest"), padding_mode="border"),
        RandZoomd(keys=["image", "label"], min_zoom=0.9, max_zoom=1.1, prob=0.5,
                  mode=("bilinear", "nearest"), padding_mode="edge"),
        # Intensité : image seulement
        RandGaussianNoised(keys=["image"], std=0.05, prob=0.3),
        RandAdjustContrastd(keys=["image"], gamma=(0.8, 1.2), prob=0.3),
    ])
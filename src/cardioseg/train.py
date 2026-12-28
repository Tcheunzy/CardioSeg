import time

import pandas as pd
import torch
from monai.losses import DiceCELoss
from monai.networks.nets import UNet
from torch.utils.data import DataLoader

from cardioseg.data import CardiacSliceDataset, get_train_transforms


def train_one_epoch(model, loader, loss_fn, optimizer, device, scaler):
    """Entraîne le modèle sur une époque complète.

    Returns:
        la perte moyenne sur l'époque (float).
    """
    model.train()                                   # mode entraînement
    perte_totale = 0.0

    for images, masques in loader:
        images = images.to(device)
        masques = masques.to(device).unsqueeze(1)   # (B, 1, H, W) pour DiceCELoss

        optimizer.zero_grad()                       # 1. remettre les gradients à zéro
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            sortie = model(images)                  # 2. prédiction
            perte = loss_fn(sortie, masques)        # 3. calcul de l'erreur
        scaler.scale(perte).backward()              # 4. calcul des gradients
        scaler.step(optimizer)                      # 5. mise à jour des poids
        scaler.update()

        perte_totale += perte.item()

    return perte_totale / len(loader)


@torch.no_grad()
def evaluate(model, loader, device, n_classes=4):
    """Calcule le Dice de chaque structure sur tout le jeu de validation.

    Returns:
        dict {classe: Dice}, pour les classes 1 (VD), 2 (myocarde) et 3 (VG).
    """
    model.eval()                                    # mode évaluation
    intersection = torch.zeros(n_classes, device=device)
    somme = torch.zeros(n_classes, device=device)

    for images, masques in loader:
        images, masques = images.to(device), masques.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            sortie = model(images)
        prediction = sortie.argmax(dim=1)           # (B, H, W) : la classe la plus probable

        for c in range(1, n_classes):
            pred_c = prediction == c
            vrai_c = masques == c
            intersection[c] += (pred_c & vrai_c).sum()
            somme[c] += pred_c.sum() + vrai_c.sum()

    dice = 2 * intersection / somme.clamp(min=1)
    return {c: dice[c].item() for c in range(1, n_classes)}




def build_model():
    """Crée un U-Net 2D à 4 classes (fond, VD, myocarde, VG)."""
    return UNet(spatial_dims=2, in_channels=1, out_channels=4,
                channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2),
                num_res_units=2)


def train_fold(fold, folds_df, preproc_dir, models_dir, n_epochs=150,
               batch_size=16, lr=1e-3, seed=42):
    """Entraîne un U-Net sur un pli et sauvegarde le meilleur modèle.

    Args:
        fold: numéro du pli de validation (0 à 4).
        folds_df: tableau id / groupe / fold.
        preproc_dir: dossier des fichiers .npz prétraités.
        models_dir: dossier où enregistrer les poids et l'historique.
        n_epochs, batch_size, lr: réglages de l'entraînement.
        seed: graine aléatoire, pour la reproductibilité.

    Returns:
        DataFrame de l'historique (une ligne par époque).
    """
    torch.manual_seed(seed)
    device = torch.device("cuda")
    models_dir.mkdir(parents=True, exist_ok=True)

    # Données du pli
    train_ids = folds_df.loc[folds_df["fold"] != fold, "id"].tolist()
    val_ids = folds_df.loc[folds_df["fold"] == fold, "id"].tolist()
    train_loader = DataLoader(
        CardiacSliceDataset(preproc_dir, train_ids, transform=get_train_transforms()),
        batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(
        CardiacSliceDataset(preproc_dir, val_ids),
        batch_size=batch_size, shuffle=False, num_workers=0)

    # Modèle, perte, optimiseur, scheduler : tout repart de zéro pour chaque pli
    model = build_model().to(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    scaler = torch.amp.GradScaler("cuda")

    meilleur_dice = 0.0
    historique = []

    for epoque in range(1, n_epochs + 1):
        debut = time.time()
        perte = train_one_epoch(model, train_loader, loss_fn, optimizer, device, scaler)
        dice = evaluate(model, val_loader, device)
        scheduler.step()                                  # réduit le pas d'apprentissage

        dice_moyen = sum(dice.values()) / len(dice)
        historique.append({
            "epoque": epoque, "perte": perte,
            "dice_vd": dice[1], "dice_myo": dice[2], "dice_vg": dice[3],
            "dice_moyen": dice_moyen, "lr": scheduler.get_last_lr()[0],
        })

        # Sauvegarde si c'est le meilleur modèle jusqu'ici
        record = ""
        if dice_moyen > meilleur_dice:
            meilleur_dice = dice_moyen
            torch.save(model.state_dict(), models_dir / f"unet_fold{fold}.pt")
            record = " *"

        print(f"Pli {fold} | époque {epoque:3d} | perte {perte:.3f} | "
              f"Dice VD {dice[1]:.3f} Myo {dice[2]:.3f} VG {dice[3]:.3f} | "
              f"{time.time() - debut:.0f} s{record}")

    historique = pd.DataFrame(historique)
    historique.to_csv(models_dir / f"historique_fold{fold}.csv", index=False)
    return historique
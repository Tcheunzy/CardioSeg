import matplotlib.pyplot as plt
import numpy as np


def show_slice(image,mask,k):
    """La fonction reçoit une image, son masque, et le numéro de la coupe, fait afficher une figure, ne retourne rien."""
    coupe = image[:,:,k]
    mask_coupe = mask[:,:,k]
    mask_visible = np.ma.masked_where(mask_coupe == 0 , mask_coupe)
    fig, axes = plt.subplots(1,2, figsize = (10,5))
    axes[0].imshow(coupe,cmap='gray')
    axes[0].set_title("Image")
    axes[0].axis("off")
    axes[1].imshow(coupe,cmap='gray')
    axes[1].imshow(mask_visible, cmap='gist_rainbow', alpha=0.5, vmin=0, vmax=3)
    axes[1].set_title("Image+mask")
    axes[1].axis("off")
    plt.show()

def show_all_slices(image,mask):
    """On prend en entrée une image et le masque correspondant à cette image. Pour chaque coupe composant cette image (donc le masque aussi), 
    on affiche l'image avec superposition du masque."""
    nb_total_coupes = image.shape[2]
    fig, axes = plt.subplots(nb_total_coupes,2, figsize = (8,4*nb_total_coupes))
    for i in range(nb_total_coupes):
        coupe = image[:,:,i]
        mask_coupe = mask[:,:,i]
        mask_coupe_visible = np.ma.masked_where(mask_coupe==0, mask_coupe)
        axes[i, 0].imshow(coupe,cmap='gray')
        axes[i, 0].set_title(f"Image - slice {i}")
        axes[i, 0].axis("off")
        axes[i, 1].imshow(coupe,cmap='gray')
        axes[i, 1].imshow(mask_coupe_visible, cmap='gist_rainbow', alpha=0.5, vmin=0, vmax=3)
        axes[i, 1].set_title(f"Image+mask slice - {i}")
        axes[i, 1].axis("off")
    plt.tight_layout()
    plt.show()

def plot_history(historique, fold=None):
    """Affiche les courbes d'apprentissage d'un entraînement.

    Args:
        historique: DataFrame renvoyé par train_fold (une ligne par époque).
        fold: numéro du pli, pour le titre (facultatif).

    Returns:
        rien : affiche une figure à trois panneaux (perte, Dice, pas d'apprentissage).
    """
    meilleure = historique.loc[historique["dice_moyen"].idxmax()]

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))

    # 1. Perte d'entraînement
    axes[0].plot(historique["epoque"], historique["perte"])
    axes[0].set_title("Perte d'entraînement")
    axes[0].set_xlabel("Époque")

    # 2. Dice de validation, par structure et moyen
    for col, nom in [("dice_vd", "VD"), ("dice_myo", "Myocarde"),
                     ("dice_vg", "VG"), ("dice_moyen", "Moyen")]:
        style = "--" if col == "dice_moyen" else "-"
        axes[1].plot(historique["epoque"], historique[col], style, label=nom)
    axes[1].axvline(meilleure["epoque"], color="gray", linestyle=":",
                    label=f"Meilleure époque ({int(meilleure['epoque'])})")
    axes[1].set_ylim(0.7, 1.0)
    axes[1].set_title("Dice de validation")
    axes[1].set_xlabel("Époque")
    axes[1].legend(loc="lower right")

    # 3. Pas d'apprentissage
    axes[2].plot(historique["epoque"], historique["lr"])
    axes[2].set_title("Pas d'apprentissage")
    axes[2].set_xlabel("Époque")

    titre = f"Pli {fold} — " if fold is not None else ""
    fig.suptitle(f"{titre}meilleur Dice moyen {meilleure['dice_moyen']:.3f} "
                 f"(VD {meilleure['dice_vd']:.3f}, Myo {meilleure['dice_myo']:.3f}, "
                 f"VG {meilleure['dice_vg']:.3f})")
    plt.tight_layout()
    plt.show()
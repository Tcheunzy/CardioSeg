import numpy as np
import matplotlib.pyplot as plt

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


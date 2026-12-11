from scipy.ndimage import zoom
import numpy as np

def resample_inplane(volume, spacing, target_spacing=1.25, is_mask=False):
    """Rééchantillonne un volume dans le plan (x, y) à un spacing cible.

    Args:
        volume: tableau 3D (image ou masque), forme (x, y, z).
        spacing: taille des voxels en mm, (sx, sy, sz).
        target_spacing: taille de pixel voulue dans le plan, en mm.
        is_mask: True pour un masque (plus proche voisin), False pour une image (linéaire).

    Returns:
        le volume rééchantillonné, et son nouveau spacing (target, target, sz).
    """
    #Calcul des facteurs de redimensions en fonction des valeurs de spacing, la profondeur n'est pas modifiée
    facteur_x = spacing[0] / target_spacing
    facteur_y = spacing[1] / target_spacing
    facteur_z = 1
    facteurs = (facteur_x, facteur_y, facteur_z)

    #ordre d'interpolation : 0 si masque, 1 sinon
    order = 0 if is_mask else 1

    #redimensionnement
    volume_rs = zoom(volume, facteurs, order = order, grid_mode=True, mode="grid-constant")
    if is_mask:
        volume_rs = volume_rs.astype(np.uint8)
    
    nouveau_spacing = (target_spacing, target_spacing, spacing[2])
    return volume_rs, nouveau_spacing

def normalize_intensity(volume, p_low=1, p_high=99):
    """La fonction normalise l'intensité des pixels du volume pour stabiliser l'entrainement du modèle sur ces images et les ramené à des beaucoup moins variables.
    Cela permet par exemple de pallier au différences d'imageurs.
    La fonction reçoit un volume ainsi que le 1percentile et le 99percentile.
    On ramene les valeurs au delà de ces bornes aux valeurs de ces bornes par clip.
    Ensuite on normalise et on return le volume normalisé."""
    borne_min = np.percentile(volume, p_low)
    borne_max = np.percentile(volume, p_high)
    volume_clipped = np.clip(volume, borne_min, borne_max)
    moyenne_volume = volume_clipped.mean()
    std_volume = volume_clipped.std()
    volume_norm = (volume_clipped - moyenne_volume) / (std_volume + 1e-8) #Protection contre une eventuelle division par 0 qui mènerait NaN ou inf.
    volume_norm = volume_norm.astype(np.float32)

    return volume_norm

def heart_extent_from_center(mask):
    """Fonction permettant de déterminer l'écart du coeur par rapport au centre de l'image.
    La fonction a en entrée un mask rééchantilloné.
    Retourne l'écart en pixel le plus important par rapport au centre."""

    xs,ys,_ = np.nonzero(mask)
    centre_x = mask.shape[0] / 2
    centre_y = mask.shape[1] / 2
    haut = centre_x - xs.min()
    bas = xs.max() - centre_x
    gauche = centre_y - ys.min()
    droite = ys.max() - centre_y
    distances = [haut, bas, gauche, droite]
    distance_max = max(distances)
    return distance_max
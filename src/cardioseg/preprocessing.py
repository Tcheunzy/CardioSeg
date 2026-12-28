import numpy as np
from scipy.ndimage import zoom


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


def crop_or_pad(volume, target_size=256):
    """La fonction reçoit un volume et présente une taille souhaité inscrite par défaut à 256pixels.
    On calcul le nombre de pixel manquant en x et en y.
    On calcul combien de pixels on doit rajouter de part et d'autres (en x et en y) du tableau pour obtenir un tableau de 256x256.
    On ajoute des pixels d'intensité 0 avec np.pad mais qu'en x et y, pas en z(sur les slices).
    On effectue le recadrage en calculant le pixel de début de recadrage en x et en y.
    Puis en recadrant le volume avec ces nouvelles coordonnées de cadrage.
    On retourne le volume recadré."""
    manque_x = max(target_size - volume.shape[0], 0) # max(..,0) permet de remplacer les valeurs négatives dans le cas ou la shape du volume est plus grande que la target size, donc aucun rajout de pixels ici.
    manque_y = max(target_size - volume.shape[1], 0)
    avant_x = manque_x // 2
    apres_x = manque_x - avant_x
    avant_y = manque_y // 2
    apres_y = manque_y - avant_y
    volume = np.pad(volume, ((avant_x, apres_x), (avant_y, apres_y), (0, 0)), mode="constant", constant_values=0)
    debut_x = ((volume.shape[0] - target_size) // 2)
    debut_y = ((volume.shape[1] - target_size) // 2)
    volume = volume[debut_x : debut_x + target_size, debut_y : debut_y + target_size, :]
    return volume

def preprocess_patient(patient, target_spacing=1.25, target_size=256, p_low=1, p_high=99):
    """La fonction reçoit un dictionnaire patient obtenu par load_patient().
    On isole les variables importantes pour la fonction.
    Ensuite on rééchantillonne pour avoir des tailles de pixels identiques entre image.
    Puis on recadre pour avoir des images de même taille.
    Enfin on normalise nos images ED et ES.
    On retourne un dictionnaire l'entiereté des infos du patient et les 2 nouvelles images/2 nouveaux masques."""
    #Isolation des variables utiles
    patient_img_ed = patient["image_ed"]
    patient_img_es = patient["image_es"]
    patient_gt_ed = patient["gt_ed"]
    patient_gt_es = patient["gt_es"]
    patient_spacing = patient["spacing"]

    #Reechantillonage des images et de leus masques
    ed_resampled, new_spacing = resample_inplane(patient_img_ed, patient_spacing, target_spacing=target_spacing)
    es_resampled, _ = resample_inplane(patient_img_es, patient_spacing, target_spacing=target_spacing)
    gt_ed_resampled, _ = resample_inplane(patient_gt_ed, patient_spacing, target_spacing=target_spacing, is_mask=True)
    gt_es_resampled, _ = resample_inplane(patient_gt_es, patient_spacing, target_spacing=target_spacing, is_mask=True)
    
    #Recadrage des images et de leurs masques
    ed_cropped = crop_or_pad(ed_resampled, target_size)
    es_cropped = crop_or_pad(es_resampled, target_size)
    gt_ed_cropped = crop_or_pad(gt_ed_resampled, target_size)
    gt_es_cropped = crop_or_pad(gt_es_resampled, target_size)

    #Normalisation des intensitées des pixels de l'image
    ed_norm = normalize_intensity(ed_cropped, p_low, p_high)
    es_norm = normalize_intensity(es_cropped, p_low, p_high)

    return {
        "id": patient["id"], 
        "info": patient["info"], 
        "image_ed": ed_norm, 
        "gt_ed": gt_ed_cropped, 
        "image_es": es_norm, 
        "gt_es": gt_es_cropped, 
        "spacing": new_spacing                   
        }
import numpy as np
import nibabel as nib

TYPES = {"ED": int, "ES": int, "NbFrame": int, "Height": float, "Weight": float, "Group": str}

def read_info(patient_dir):
    "Lit le fichier Info.cfg d'un patient ACDC et l'affiche comme TYPES"
    info_path = patient_dir/"Info.cfg"
    lines = info_path.read_text().splitlines()
    info = {}
    for line in lines:
        if not line.strip():
            continue
        cle,valeur = line.split(":",1)
        cle = cle.strip()
        valeur = valeur.strip()
        info[cle] = TYPES[cle](valeur)

    return info


def load_nifti(path, is_mask=False):
    "Lit le fichier, détermine si c'est un mask ou non et en tire un tableau."
    img = nib.load(path)
    data = img.get_fdata()
    if is_mask:
        data = data.astype(np.uint8)
    else:
        data = np.float32(data)
    spacing = img.header.get_zooms()

    return data, spacing




def load_patient(patient_dir):
    """Charge les données ED/ES d'un patient ACDC.

        Args:
            patient_dir: dossier du patient (Path).

        Returns:
            dict avec "id", "info" (dict de read_info), "image_ed", "gt_ed",
            "image_es", "gt_es" (tableaux numpy) et "spacing" (tuple de float, en mm).
    """

    id_patient = patient_dir.name 
    info_patient = read_info(patient_dir)
    ed = info_patient["ED"]
    es = info_patient["ES"]
    
    patient_es_img_path = patient_dir/f"{id_patient}_frame{es:02d}.nii.gz"
    patient_es_img_gt_path = patient_dir/f"{id_patient}_frame{es:02d}_gt.nii.gz"
    patient_ed_img_path = patient_dir/f"{id_patient}_frame{ed:02d}.nii.gz"
    patient_ed_img_gt_path = patient_dir/f"{id_patient}_frame{ed:02d}_gt.nii.gz"

    es_img, es_img_spacing = load_nifti(patient_es_img_path)
    es_img_gt, es_img_gt_spacing = load_nifti(patient_es_img_gt_path, is_mask=True)
    ed_img, ed_img_spacing = load_nifti(patient_ed_img_path)
    ed_img_gt, ed_img_gt_spacing = load_nifti(patient_ed_img_gt_path, is_mask=True)

    assert es_img.shape == es_img_gt.shape, f"{id_patient} : formes ES différentes"
    assert ed_img.shape == ed_img_gt.shape, f"{id_patient} : formes ED différentes"
    assert es_img_spacing == es_img_gt_spacing, f"{id_patient} : spacing ES différentes"
    assert ed_img_spacing == ed_img_gt_spacing, f"{id_patient} : spacing ED différentes"

    return {
        "id": id_patient, 
        "info": info_patient, 
        "image_ed": ed_img, 
        "gt_ed": ed_img_gt, 
        "image_es": es_img, 
        "gt_es": es_img_gt, 
        "spacing": tuple(float(v) for v in ed_img_spacing)                   
        }

def save_preprocessed(patient, output_dir):
    """Fonction permettant de sauvegarder les images ed et es et masques correspondant prétraités
      d'un patient avec le spacing associé."""
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir/f"{patient["id"]}.npz", 
                        image_ed=patient["image_ed"], 
                        image_es=patient["image_es"], 
                        gt_ed=patient["gt_ed"], 
                        gt_es=patient["gt_es"], 
                        spacing=patient["spacing"])
    

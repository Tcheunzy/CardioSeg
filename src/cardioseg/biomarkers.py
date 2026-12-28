import numpy as np

FEATURES = ["vol_vg_ed_idx", "fe_vg", "vol_vd_ed_idx", "fe_vd", "masse_myo_idx", "rapport_masse_myo_vol_vg"]

def compute_volume(mask, spacing, class_number):
    """La fonction compte le volume de tissus appartenant à une des 3 classes, en prenant
    en entrée le masque, le spacing de l'image et la classe du tissus choisi.
    La fonction renvoie le volume du tissus pour cette image en mL."""
    nb_voxels = (mask == class_number).sum()
    volume_voxel = np.prod(spacing)
    volume_ml = (nb_voxels*volume_voxel)/1000 #afin d'avoir le passage du volume en mm3 à mL.
    volume_ml = float(volume_ml)
    return volume_ml    

def calcul_fraction_ejection(volume_ed, volume_es):
    """Calcule de la fraction d'éjection, prenant en compte le volume télésystolique et télédiastolique pour fournir en sortie la fe en %age."""
    fe = ((volume_ed-volume_es)/volume_ed)*100
    return fe

def calcul_masse_myocardique(volume_myo):
    """Calcule de la masse myocardique, prenant le volume du myocarde en mL pour le passer en g (par multiplication par 1.05g/mL)."""
    masse_myocardique = volume_myo*1.05
    return masse_myocardique

def summarize_patient(patient):
    """Fonction permettant de récupérer un recap patient avec les informations nécéssaires.
    La fonctio prend en entrée un dictionnaire et donne en sortie un dictionnaire.
    Ce dictionnaire de sortie contient : id, groupe, nb de frame, nb de coupes, spacing, espacemententre coupes,
    volumedu VG et du VD en ED et ES, FE du VG et du VD et la masse myocardique en ED."""
    row = {}

    #1 - Données du patient
    row["id"] = patient["id"]
    row["groupe"] = patient["info"]["Group"]
    row["height"] = patient["info"]["Height"]
    row["weight"] = patient["info"]["Weight"]
    row["nb_frames"] = patient["info"]["NbFrame"]
    row["slices"] = patient["image_ed"].shape[2]
    row["spacing_xy"] = patient["spacing"][0]
    row["spacing_z"] = patient["spacing"][2]

    #2. Volumes (en mL)
    spacing = patient["spacing"]
    row["vol_vg_ed"] = compute_volume(patient["gt_ed"], spacing, 3)
    row["vol_vg_es"] = compute_volume(patient["gt_es"], spacing, 3)
    row["vol_vd_ed"] = compute_volume(patient["gt_ed"], spacing, 1)
    row["vol_vd_es"] = compute_volume(patient["gt_es"], spacing, 1)
    row["vol_myo_ed"] = compute_volume(patient["gt_ed"], spacing, 2)

    #3. Mesure des fractions d'éjection (en %), à partir des volumes de row
    row["fe_vg"] = calcul_fraction_ejection(row["vol_vg_ed"],row["vol_vg_es"])
    row["fe_vd"] = calcul_fraction_ejection(row["vol_vd_ed"],row["vol_vd_es"])

    #4. Mesure de la masse myocardique en g
    row["masse_myo"] = calcul_masse_myocardique(row["vol_myo_ed"])

    return row

def add_derived_columns(df):
    """La fonction reçoit le dataframe du résumé patient et ajoute ces variables, renvoyant donc le df complété."""
    df = df.copy()
    df["bsa"] = np.sqrt((df["height"] * df["weight"])/3600)
    df["vol_vg_ed_idx"] = df["vol_vg_ed"] / df["bsa"]
    df["vol_vd_ed_idx"] = df["vol_vd_ed"] / df["bsa"]
    df["vol_myo_ed_idx"] = df["vol_myo_ed"] / df["bsa"]
    df["masse_myo_idx"] = df["masse_myo"] / df["bsa"]
    df["rapport_masse_myo_vol_vg"] = df["masse_myo"] / df["vol_vg_ed"]
    return df
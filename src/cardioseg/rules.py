SEUIL_FE_VG = 40
SEUIL_VOL_VG = 100
SEUIL_FE_VD = 40
SEUIL_VOL_VD = 110
SEUIL_RAPPORT = 1.0

def predict_rules(row):
    """La fonction reçoit une ligne du dataframe et return un texte correspondant à un des 5 groupes de patient."""
    if row["fe_vg"] < SEUIL_FE_VG:
        
        if row["vol_vg_ed_idx"] > SEUIL_VOL_VG:
            return "DCM"
        
        else:
            return "MINF"
        
    elif row["fe_vd"] < SEUIL_FE_VD or row["vol_vd_ed_idx"] > SEUIL_VOL_VD :
        return "RV"
    
    elif row["rapport_masse_myo_vol_vg"] > SEUIL_RAPPORT :
        return "HCM"
    
    else:
        return "NOR"
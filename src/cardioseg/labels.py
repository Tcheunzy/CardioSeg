"""Libellés et seuils partagés (API, interface, HeartBot)."""
from cardioseg.rules import (
    SEUIL_FE_VD,
    SEUIL_FE_VG,
    SEUIL_RAPPORT,
    SEUIL_VOL_VD,
    SEUIL_VOL_VG,
)

DIAGNOSIS_LABELS = {
    "NOR": "Normal",
    "DCM": "Dilated cardiomyopathy",
    "HCM": "Hypertrophic cardiomyopathy",
    "MINF": "Previous myocardial infarction",
    "RV": "Abnormal right ventricle",
}

DIAGNOSIS_LABELS_FR = {
    "NOR": "Examen normal",
    "DCM": "Cardiomyopathie dilatée",
    "HCM": "Cardiomyopathie hypertrophique",
    "MINF": "Séquelle d'infarctus du myocarde",
    "RV": "Anomalie du ventricule droit",
}

# Critère de masse de la HCM dans ACDC (non utilisé par les règles du projet)
SEUIL_MASSE_IDX = 110

# (clé, libellé, unité, décimales, test d'anomalie, seuil en texte)
BIOMARKERS = [
    ("vol_vg_ed", "LV end-diastolic volume", "mL", 1, None, None),
    ("vol_vg_es", "LV end-systolic volume", "mL", 1, None, None),
    ("fe_vg", "LV ejection fraction", "%", 1, lambda v: v < SEUIL_FE_VG, f"< {SEUIL_FE_VG}"),
    ("vol_vg_ed_idx", "LV end-diastolic volume (indexed)", "mL/m²", 1,
     lambda v: v > SEUIL_VOL_VG, f"> {SEUIL_VOL_VG}"),
    ("vol_vd_ed", "RV end-diastolic volume", "mL", 1, None, None),
    ("vol_vd_es", "RV end-systolic volume", "mL", 1, None, None),
    ("fe_vd", "RV ejection fraction", "%", 1, lambda v: v < SEUIL_FE_VD, f"< {SEUIL_FE_VD}"),
    ("vol_vd_ed_idx", "RV end-diastolic volume (indexed)", "mL/m²", 1,
     lambda v: v > SEUIL_VOL_VD, f"> {SEUIL_VOL_VD}"),
    ("masse_myo", "Myocardial mass", "g", 1, None, None),
    ("masse_myo_idx", "Myocardial mass (indexed)", "g/m²", 1,
     lambda v: v > SEUIL_MASSE_IDX, f"> {SEUIL_MASSE_IDX}"),
    ("rapport_masse_myo_vol_vg", "Mass / LV end-diastolic volume ratio", "g/mL", 2,
     lambda v: v > SEUIL_RAPPORT, f"> {SEUIL_RAPPORT}"),
    ("bsa", "Body surface area", "m²", 2, None, None),
]

FEATURE_LABELS = {key: label for key, label, *_ in BIOMARKERS}

FEATURE_LABELS_FR = {
    "vol_vg_ed": "Volume télédiastolique du VG",
    "vol_vg_es": "Volume télésystolique du VG",
    "fe_vg": "Fraction d'éjection du VG",
    "vol_vg_ed_idx": "Volume télédiastolique du VG indexé",
    "vol_vd_ed": "Volume télédiastolique du VD",
    "vol_vd_es": "Volume télésystolique du VD",
    "fe_vd": "Fraction d'éjection du VD",
    "vol_vd_ed_idx": "Volume télédiastolique du VD indexé",
    "masse_myo": "Masse myocardique",
    "masse_myo_idx": "Masse myocardique indexée",
    "rapport_masse_myo_vol_vg": "Rapport masse / volume télédiastolique du VG",
    "bsa": "Surface corporelle",
}

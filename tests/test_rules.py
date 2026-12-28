"""Tests des règles diagnostiques (src/cardioseg/rules.py).

Chaque cas est un patient typique, loin des seuils, dont le diagnostic est évident.
"""
import pandas as pd
import pytest

from cardioseg.rules import predict_rules

CAS = [
    # fe_vg, vol_vg_ed_idx, fe_vd, vol_vd_ed_idx, rapport, diagnostic attendu
    (25, 130, 50, 80, 0.6, "DCM"),    # FE basse + VG dilaté
    (30, 85, 55, 75, 0.8, "MINF"),    # FE basse, VG non dilaté
    (55, 80, 30, 130, 0.7, "RV"),     # VD dilaté et qui se contracte mal
    (70, 70, 60, 70, 1.4, "HCM"),     # muscle épais par rapport à la cavité
    (60, 80, 55, 80, 0.7, "NOR"),     # tout est normal
]


@pytest.mark.parametrize("fe_vg, vol_vg, fe_vd, vol_vd, rapport, attendu", CAS)
def test_predict_rules_cas_typiques(fe_vg, vol_vg, fe_vd, vol_vd, rapport, attendu):
    patient = pd.Series({
        "fe_vg": fe_vg,
        "vol_vg_ed_idx": vol_vg,
        "fe_vd": fe_vd,
        "vol_vd_ed_idx": vol_vd,
        "rapport_masse_myo_vol_vg": rapport,
    })
    assert predict_rules(patient) == attendu
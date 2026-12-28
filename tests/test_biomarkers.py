"""Tests des calculs de biomarqueurs (src/cardioseg/biomarkers.py)."""
import numpy as np
import pytest

from cardioseg.biomarkers import (
    calcul_fraction_ejection,
    calcul_masse_myocardique,
    compute_volume,
)

SPACING = (1.25, 1.25, 10.0)  # 1 voxel = 1,25 x 1,25 x 10 = 15,625 mm³


def test_compute_volume_cube_connu():
    # 5 x 4 x 2 = 40 voxels de VG -> 40 x 15,625 mm³ = 625 mm³ = 0,625 mL
    mask = np.zeros((10, 10, 4), dtype=np.uint8)
    mask[0:5, 0:4, 0:2] = 3
    assert compute_volume(mask, SPACING, 3) == pytest.approx(0.625)


def test_compute_volume_ne_compte_que_la_classe_demandee():
    mask = np.zeros((10, 10, 4), dtype=np.uint8)
    mask[0:5, 0:4, 0:2] = 3      # 40 voxels de VG
    mask[6:8, 6:8, 0] = 1        # 4 voxels de VD, qui ne doivent pas être comptés
    assert compute_volume(mask, SPACING, 3) == pytest.approx(0.625)
    assert compute_volume(mask, SPACING, 1) == pytest.approx(4 * 15.625 / 1000)


def test_compute_volume_classe_absente():
    mask = np.zeros((10, 10, 4), dtype=np.uint8)
    assert compute_volume(mask, SPACING, 3) == pytest.approx(0)


def test_fraction_ejection():
    # Le VG passe de 100 mL à 40 mL : il éjecte 60 % de son volume
    assert calcul_fraction_ejection(100, 40) == pytest.approx(60)


def test_fraction_ejection_coeur_immobile():
    assert calcul_fraction_ejection(100, 100) == pytest.approx(0)


def test_masse_myocardique():
    # 100 mL de myocarde x 1,05 g/mL = 105 g
    assert calcul_masse_myocardique(100) == pytest.approx(105)
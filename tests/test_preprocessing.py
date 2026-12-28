"""Tests du prétraitement (src/cardioseg/preprocessing.py)."""
import numpy as np
import pytest

from cardioseg.preprocessing import crop_or_pad, normalize_intensity, resample_inplane


def test_resample_double_la_taille_et_met_a_jour_le_spacing():
    volume = np.random.default_rng(0).random((100, 100, 4))
    vol_rs, spacing = resample_inplane(volume, (2.5, 2.5, 10.0), target_spacing=1.25)
    assert vol_rs.shape == (200, 200, 4)          # pixels 2 fois plus petits
    assert spacing == pytest.approx((1.25, 1.25, 10.0))   # l'épaisseur ne change pas


def test_resample_masque_garde_des_etiquettes_entieres():
    mask = np.zeros((40, 40, 2), dtype=np.uint8)
    mask[10:30, 10:30, :] = 3
    mask[15:25, 15:25, :] = 2
    mask_rs, _ = resample_inplane(mask, (2.0, 2.0, 10.0), target_spacing=1.25, is_mask=True)
    assert mask_rs.dtype == np.uint8
    # pas de valeur intermédiaire inventée (comme 2,5) : seulement des étiquettes existantes
    assert set(np.unique(mask_rs)) <= {0, 2, 3}


@pytest.mark.parametrize("forme", [(200, 300, 5), (300, 200, 5), (256, 256, 5), (180, 180, 5)])
def test_crop_or_pad_donne_toujours_256(forme):
    volume = np.ones(forme)
    assert crop_or_pad(volume, target_size=256).shape == (256, 256, forme[2])


def test_crop_or_pad_garde_le_centre():
    volume = np.zeros((200, 300, 1))
    volume[100, 150, 0] = 1                  # un repère au centre de l'image
    out = crop_or_pad(volume, target_size=256)
    assert out[128, 128, 0] == 1             # il doit rester au centre


def test_normalize_intensity_centre_et_reduit():
    volume = np.random.default_rng(0).normal(500, 120, size=(64, 64, 8))
    out = normalize_intensity(volume)
    assert out.dtype == np.float32
    assert out.mean() == pytest.approx(0, abs=1e-3)
    assert out.std() == pytest.approx(1, abs=1e-2)
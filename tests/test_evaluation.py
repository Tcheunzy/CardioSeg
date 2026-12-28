"""Tests du Dice 3D (src/cardioseg/evaluation.py)."""
import numpy as np
import pytest

from cardioseg.evaluation import dice_3d


def masque_vide():
    return np.zeros((10, 10, 2), dtype=np.uint8)


def test_dice_prediction_parfaite():
    pred = masque_vide()
    pred[0:2, 0:2, 0] = 3                    # un carré de 4 pixels de VG
    gt = pred.copy()                         # exactement le même
    assert dice_3d(pred, gt, 3) == pytest.approx(1.0)


def test_dice_aucun_recouvrement():
    pred, gt = masque_vide(), masque_vide()
    pred[0:2, 0:2, 0] = 3                    # en haut à gauche
    gt[8:10, 8:10, 0] = 3                    # en bas à droite
    assert dice_3d(pred, gt, 3) == pytest.approx(0.0)


def test_dice_classe_absente_des_deux():
    # Ni le modèle ni l'expert ne voient de VG : accord parfait, et pas de 0 / 0
    assert dice_3d(masque_vide(), masque_vide(), 3) == pytest.approx(1.0)


def test_dice_recouvrement_partiel():
    pred, gt = masque_vide(), masque_vide()
    pred[0:2, 0:2, 0] = 3                    # 4 pixels
    gt[0:2, 0:4, 0] = 3                      # 8 pixels, qui contiennent les 4
    # 2 x 4 / (4 + 8) = 0,667
    assert dice_3d(pred, gt, 3) == pytest.approx(8 / 12)


def test_dice_ignore_les_autres_classes():
    pred, gt = masque_vide(), masque_vide()
    pred[0:2, 0:2, 0] = 3
    gt[0:2, 0:2, 0] = 3
    gt[5:7, 5:7, 1] = 1                      # du VD en plus dans le vrai masque
    assert dice_3d(pred, gt, 3) == pytest.approx(1.0)
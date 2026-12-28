"""Tests de l'inférence (src/cardioseg/inference.py), sans les vrais U-Net."""
import numpy as np
import pytest
import torch

from cardioseg.inference import keep_largest_component, predict_ensemble, uncertainty_score


class ModeleFactice(torch.nn.Module):
    """Faux U-Net : prédit la même classe partout, avec une grande assurance."""

    def __init__(self, classe):
        super().__init__()
        self.classe = classe

    def forward(self, x):
        n, _, h, w = x.shape
        logits = torch.zeros(n, 4, h, w)
        logits[:, self.classe] = 10.0
        return logits


# ---------- keep_largest_component ----------

def test_keep_largest_component_supprime_la_tache_isolee():
    mask = np.zeros((20, 20, 3), dtype=np.uint8)
    mask[2:8, 2:8, :] = 3            # le vrai VG : un gros bloc
    mask[15, 15, 1] = 3              # une tache isolée loin du cœur
    out = keep_largest_component(mask, classes=(3,))
    assert out[15, 15, 1] == 0                      # la tache est effacée
    assert (out[2:8, 2:8, :] == 3).all()            # le gros bloc est intact


def test_keep_largest_component_ne_touche_pas_les_autres_classes():
    mask = np.zeros((20, 20, 3), dtype=np.uint8)
    mask[2:8, 2:8, :] = 3
    mask[15, 15, 1] = 2              # un pixel isolé de myocarde
    out = keep_largest_component(mask, classes=(3,))
    assert out[15, 15, 1] == 2       # on ne nettoie que le VG


def test_keep_largest_component_ne_modifie_pas_l_original():
    mask = np.zeros((20, 20, 3), dtype=np.uint8)
    mask[2:8, 2:8, :] = 3
    mask[15, 15, 1] = 3
    keep_largest_component(mask, classes=(3,))
    assert mask[15, 15, 1] == 3      # le masque d'entrée est resté tel quel


def test_keep_largest_component_classe_absente():
    mask = np.zeros((20, 20, 3), dtype=np.uint8)
    out = keep_largest_component(mask)
    assert (out == 0).all()          # pas d'erreur, rien à faire


# ---------- predict_ensemble ----------

def test_predict_ensemble_formes_et_types():
    volume = np.random.default_rng(0).random((16, 16, 3)).astype(np.float32)
    masque, incert = predict_ensemble([ModeleFactice(3)] * 2, volume, "cpu")
    assert masque.shape == (16, 16, 3) and masque.dtype == np.uint8
    assert incert.shape == (16, 16, 3) and incert.dtype == np.float32


def test_predict_ensemble_modeles_d_accord():
    volume = np.zeros((16, 16, 3), dtype=np.float32)
    masque, incert = predict_ensemble([ModeleFactice(3)] * 3, volume, "cpu")
    assert (masque == 3).all()       # tous disent VG
    assert incert.max() < 0.01       # aucune hésitation


def test_predict_ensemble_modeles_en_desaccord():
    # Un modèle dit VD, l'autre VG : la probabilité moyenne est 50 / 50,
    # soit une entropie de log(2) / log(4) = 0,5
    volume = np.zeros((16, 16, 3), dtype=np.float32)
    _, incert = predict_ensemble([ModeleFactice(1), ModeleFactice(3)], volume, "cpu")
    assert incert.mean() == pytest.approx(0.5, abs=0.01)


# ---------- uncertainty_score ----------

def test_uncertainty_score_moyenne_sur_le_coeur():
    masque = np.zeros((20, 20, 3), dtype=np.uint8)
    masque[5:15, 5:15, :] = 3
    incert = np.full((20, 20, 3), 0.4, dtype=np.float32)
    assert uncertainty_score(masque, incert) == pytest.approx(0.4)


def test_uncertainty_score_sans_coeur():
    masque = np.zeros((20, 20, 3), dtype=np.uint8)
    incert = np.zeros((20, 20, 3), dtype=np.float32)
    assert np.isnan(uncertainty_score(masque, incert))
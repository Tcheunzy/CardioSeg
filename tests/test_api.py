"""Tests de l'API (src/cardioseg/api.py), sans les vrais modèles."""
import gzip

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cardioseg.api import api, get_analyzer


def faux_analyzer(patient):
    """Remplace analyze_patient : renvoie un résultat fixe, au bon format."""
    z = patient["image_ed"].shape[2]
    return {
        "diagnostic_ml": "DCM",
        "confiance": 0.81,
        "a_confirmer": False,
        "diagnostic_regles": "DCM",
        "probabilites": {"DCM": 0.81, "HCM": 0.01, "MINF": 0.15, "NOR": 0.02, "RV": 0.01},
        "incertitude_segmentation": float("nan"),     # NaN doit devenir null dans le JSON
        "biomarqueurs": {"fe_vg": 22.0, "vol_vg_ed_idx": 130.0, "id": "x", "slices": z},
        "contributions": {"fe_vg": 1.7, "vol_vg_ed_idx": 2.0},
        "pred_ed": np.zeros((256, 256, z)),            # ne doit PAS apparaître dans le JSON
    }


@pytest.fixture
def client():
    api.dependency_overrides[get_analyzer] = lambda: faux_analyzer
    yield TestClient(api)
    api.dependency_overrides.clear()


def nifti_bytes(shape=(64, 64, 8), zooms=(1.5, 1.5, 10.0)):
    affine = np.diag([*zooms, 1.0])
    img = nib.Nifti1Image(np.random.default_rng(0).random(shape).astype(np.float32), affine)
    return gzip.compress(img.to_bytes())


def envoyer(client, ed=None, es=None, height=180, weight=80, nom_ed="ed.nii.gz"):
    files = {
        "ed_file": (nom_ed, ed if ed is not None else nifti_bytes()),
        "es_file": ("es.nii.gz", es if es is not None else nifti_bytes()),
    }
    return client.post("/predict", files=files,
                       data={"height_cm": height, "weight_kg": weight})


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_renvoie_le_diagnostic(client):
    r = envoyer(client)
    assert r.status_code == 200
    body = r.json()
    assert body["diagnosis"] == "DCM"
    assert body["diagnosis_label"] == "Dilated cardiomyopathy"
    assert body["confidence"] == pytest.approx(0.81)
    assert body["needs_confirmation"] is False
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)


def test_predict_json_sans_tableaux_et_sans_nan(client):
    body = envoyer(client).json()
    assert "pred_ed" not in body                       # pas de masques dans la réponse
    assert body["segmentation_uncertainty"] is None     # NaN converti en null
    assert body["biomarkers"]["fe_vg"] == pytest.approx(22.0)
    assert body["biomarkers"]["masse_myo"] is None      # absent -> null


def test_predict_formes_differentes(client):
    r = envoyer(client, es=nifti_bytes(shape=(64, 64, 6)))
    assert r.status_code == 422


def test_predict_fichier_pas_nifti(client):
    r = envoyer(client, nom_ed="image.png")
    assert r.status_code == 422


def test_predict_taille_impossible(client):
    r = envoyer(client, height=20)
    assert r.status_code == 422


def test_predict_fichier_manquant(client):
    r = client.post("/predict", files={"ed_file": ("ed.nii.gz", nifti_bytes())},
                    data={"height_cm": 180, "weight_kg": 80})
    assert r.status_code == 422


def test_predict_aucun_coeur_detecte(client):
    def analyzer_sans_coeur(patient):
        raise ValueError("No left ventricle detected in the images.")

    api.dependency_overrides[get_analyzer] = lambda: analyzer_sans_coeur
    r = envoyer(client)
    assert r.status_code == 422                       # erreur explicite, pas un plantage (500)
    assert "No left ventricle" in r.json()["detail"]
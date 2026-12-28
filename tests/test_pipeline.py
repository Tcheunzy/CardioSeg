"""Tests de l'explication du diagnostic (src/cardioseg/pipeline.py)."""
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cardioseg.biomarkers import FEATURES
from cardioseg.pipeline import analyze_patient, explain_prediction


@pytest.fixture
def classifieur_et_donnees():
    """Un petit classifieur entraîné sur des données aléatoires (même structure que le vrai)."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, len(FEATURES))), columns=FEATURES)
    y = np.array(["DCM", "NOR", "RV"] * 20)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
    return clf, X


def test_explain_prediction_une_contribution_par_variable(classifieur_et_donnees):
    clf, X = classifieur_et_donnees
    contrib = explain_prediction(clf, X.iloc[[0]], "DCM")
    assert set(contrib) == set(FEATURES)


def test_explain_prediction_somme_egale_au_score_du_modele(classifieur_et_donnees):
    # Propriété fondamentale de SHAP pour un modèle linéaire :
    # contributions + valeur de base (ici l'intercept) = score du modèle pour la classe
    clf, X = classifieur_et_donnees
    x = X.iloc[[0]]
    classes = list(clf.classes_)
    for classe in classes:
        k = classes.index(classe)
        contrib = explain_prediction(clf, x, classe)
        intercept = clf.named_steps["logisticregression"].intercept_[k]
        score = clf.decision_function(x)[0][k]
        assert sum(contrib.values()) + intercept == pytest.approx(score)


class ModeleFondPartout(torch.nn.Module):
    """Faux U-Net qui ne voit jamais de cœur : il prédit le fond (classe 0) partout."""

    def forward(self, x):
        n, _, h, w = x.shape
        logits = torch.zeros(n, 4, h, w)
        logits[:, 0] = 10.0
        return logits


def test_analyze_patient_refuse_une_image_sans_coeur():
    image = np.random.default_rng(0).random((64, 64, 4)).astype(np.float32)
    patient = {
        "id": "test",
        "image_ed": image,
        "image_es": image,
        "spacing": (1.25, 1.25, 10.0),
        "info": {"Height": 175.0, "Weight": 70.0},
    }
    # Sans VG détecté, la FE vaudrait 0 / 0 : on veut une erreur claire, pas un plantage
    with pytest.raises(ValueError, match="No left ventricle"):
        analyze_patient(patient, [ModeleFondPartout()], classifier=None, device="cpu")
"""Tests de l'explication du diagnostic (src/cardioseg/pipeline.py)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cardioseg.biomarkers import FEATURES
from cardioseg.pipeline import explain_prediction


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
"""Chargement unique des modèles, partagé par l'API et l'interface Dash."""
import os
from functools import lru_cache
from pathlib import Path

import joblib
import torch

from cardioseg.inference import load_models


def get_device():
    """GPU NVIDIA si disponible, sinon puce Apple, sinon processeur."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_models_dir():
    """Dossier des modèles : variable d'environnement, sinon models/ (depuis la racine)."""
    return Path(os.environ.get("CARDIOSEG_MODELS_DIR", "models"))


@lru_cache(maxsize=1)
def get_resources():
    """Charge les 5 U-Net et le classifieur UNE seule fois par processus.

    Renvoie : (liste des modèles, classifieur, device).
    """
    device = get_device()
    models_dir = get_models_dir()
    models = load_models(models_dir, device)
    classifier = joblib.load(models_dir / "classifieur_logreg.joblib")
    return models, classifier, device
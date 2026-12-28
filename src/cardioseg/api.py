"""API REST de CardioSeg : analyse d'une IRM cardiaque à partir de fichiers NIfTI."""
import math
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from cardioseg.io import load_nifti
from cardioseg.pipeline import analyze_patient
from cardioseg.resources import get_resources

API_VERSION = "1.0.0"

DIAGNOSIS_LABELS = {
    "NOR": "Normal",
    "DCM": "Dilated cardiomyopathy",
    "HCM": "Hypertrophic cardiomyopathy",
    "MINF": "Previous myocardial infarction",
    "RV": "Abnormal right ventricle",
}

BIOMARKER_KEYS = [
    "vol_vg_ed", "vol_vg_es", "fe_vg", "vol_vg_ed_idx",
    "vol_vd_ed", "vol_vd_es", "fe_vd", "vol_vd_ed_idx",
    "masse_myo", "masse_myo_idx", "rapport_masse_myo_vol_vg", "bsa",
]

api = FastAPI(
    title="CardioSeg API",
    version=API_VERSION,
    description=(
        "Segmentation of cardiac cine MRI (ensemble of 5 U-Nets), clinical biomarkers "
        "and diagnosis (logistic regression + clinical rules). "
        "Research prototype — not for clinical use."
    ),
)


# ---------- Le format de la réponse ----------
class PredictionResponse(BaseModel):
    diagnosis: str
    diagnosis_label: str
    confidence: float
    needs_confirmation: bool
    rules_diagnosis: str
    probabilities: dict[str, float]
    segmentation_uncertainty: float | None
    biomarkers: dict[str, float | None]
    contributions: dict[str, float]


# ---------- Dépendance : la fonction d'analyse ----------
def get_analyzer():
    """Fournit la fonction d'analyse avec les vrais modèles.

    Les tests remplacent cette dépendance par une version factice,
    ce qui permet de tester l'API sans charger les U-Net.
    """
    models, classifier, device = get_resources()

    def analyzer(patient):
        return analyze_patient(patient, models, classifier, device)

    return analyzer


# ---------- Fonctions utilitaires ----------
def nifti_from_upload(upload: UploadFile):
    """Lit un fichier NIfTI envoyé à l'API. Renvoie (volume, spacing)."""
    nom = upload.filename or ""
    if nom.endswith(".nii.gz"):
        suffixe = ".nii.gz"
    elif nom.endswith(".nii"):
        suffixe = ".nii"
    else:
        raise HTTPException(422, f"'{nom}' is not a NIfTI file (.nii or .nii.gz).")

    donnees = upload.file.read()
    with tempfile.TemporaryDirectory() as tmp:
        chemin = Path(tmp) / f"upload{suffixe}"
        chemin.write_bytes(donnees)
        try:
            volume, spacing = load_nifti(chemin)
        except Exception as e:  # fichier corrompu ou illisible
            raise HTTPException(422, f"Cannot read '{nom}': {e}") from e
    return volume, tuple(float(s) for s in spacing)


def nan_to_none(x):
    """JSON n'accepte pas NaN : on le remplace par null."""
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else x


# ---------- Les routes ----------
@api.get("/health")
def health():
    """Vérifie que le service répond."""
    return {"status": "ok", "version": API_VERSION}


@api.post("/predict", response_model=PredictionResponse)
def predict(
    ed_file: Annotated[UploadFile, File(description="End-diastolic frame (.nii or .nii.gz)")],
    es_file: Annotated[UploadFile, File(description="End-systolic frame (.nii or .nii.gz)")],
    height_cm: Annotated[float, Form(gt=50, lt=250, description="Height in cm")],
    weight_kg: Annotated[float, Form(gt=10, lt=300, description="Weight in kg")],
    analyzer: Annotated[Callable, Depends(get_analyzer)],
):
    """Analyse un patient : segmentation, biomarqueurs, diagnostic et explication."""
    image_ed, spacing_ed = nifti_from_upload(ed_file)
    image_es, spacing_es = nifti_from_upload(es_file)

    if image_ed.ndim != 3 or image_ed.shape != image_es.shape:
        raise HTTPException(422, f"ED and ES must be 3D volumes of the same shape "
                                 f"(got {image_ed.shape} and {image_es.shape}).")
    if not all(math.isclose(a, b, rel_tol=1e-3) for a, b in zip(spacing_ed, spacing_es,
                                                                  strict=True)):
        raise HTTPException(422, "ED and ES have different voxel spacings.")

    patient = {
        "id": "api_patient",
        "image_ed": image_ed,
        "image_es": image_es,
        "spacing": spacing_ed,
        "info": {"Height": height_cm, "Weight": weight_kg,
                 "NbFrame": None, "ED": None, "ES": None},
    }
    try:
        r = analyzer(patient)
    except ValueError as e:              # ex. : aucun cœur détecté dans les images
        raise HTTPException(422, str(e)) from e

    return PredictionResponse(
        diagnosis=r["diagnostic_ml"],
        diagnosis_label=DIAGNOSIS_LABELS.get(r["diagnostic_ml"], r["diagnostic_ml"]),
        confidence=r["confiance"],
        needs_confirmation=r["a_confirmer"],
        rules_diagnosis=r["diagnostic_regles"],
        probabilities=r["probabilites"],
        segmentation_uncertainty=nan_to_none(r["incertitude_segmentation"]),
        biomarkers={k: nan_to_none(r["biomarqueurs"].get(k)) for k in BIOMARKER_KEYS},
        contributions=r["contributions"],
    )
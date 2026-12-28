"""Chaîne complète d'analyse d'un patient : de l'IRM au diagnostic expliqué."""
import pandas as pd

from cardioseg.biomarkers import FEATURES, add_derived_columns, summarize_patient
from cardioseg.inference import keep_largest_component, predict_ensemble, uncertainty_score
from cardioseg.preprocessing import crop_or_pad, normalize_intensity, resample_inplane
from cardioseg.rules import predict_rules

SEUIL_CONFIANCE = 0.70   # choisi sur la validation croisée


def preprocess_image(volume, spacing, target_spacing=1.25, target_size=256):
    """Prétraite UN volume image, sans masque (cas d'un nouveau patient).

    Mêmes étapes et même ordre que preprocess_patient : rééchantillonnage,
    recadrage, normalisation.
    """
    vol, new_spacing = resample_inplane(volume, spacing, target_spacing=target_spacing)
    vol = crop_or_pad(vol, target_size=target_size)
    vol = normalize_intensity(vol)
    return vol, new_spacing


def explain_prediction(classifier, x, classe):
    """Contributions SHAP (exactes pour un modèle linéaire) vers une classe.

    Reçoit : le pipeline (scaler + LogReg), la ligne de variables du patient
             (DataFrame d'une ligne), et la classe à expliquer.
    Renvoie : un dictionnaire {variable: contribution}.
    """
    scaler = classifier.named_steps["standardscaler"]
    lr = classifier.named_steps["logisticregression"]
    z = scaler.transform(x)[0]                       # valeurs standardisées
    k = list(lr.classes_).index(classe)
    return {f: float(c) for f, c in zip(FEATURES, lr.coef_[k] * z, strict=True)}


def analyze_patient(patient, models, classifier, device):
    """Analyse complète d'un patient, exactement comme dans le protocole de test.

    Reçoit : un dictionnaire patient (id, image_ed, image_es, spacing, info avec
             Height et Weight), la liste des 5 U-Net, le classifieur, le device.
    Renvoie : un dictionnaire avec images, masques, incertitudes, biomarqueurs,
              diagnostics, probabilités, alerte et contributions SHAP.
    """
    # 1. Prétraitement des deux volumes images (les masques experts sont ignorés)
    image_ed, spacing = preprocess_image(patient["image_ed"], patient["spacing"])
    image_es, _ = preprocess_image(patient["image_es"], patient["spacing"])

    # 2. Segmentation par l'ensemble, puis nettoyage du VG
    pred_ed, incert_ed = predict_ensemble(models, image_ed, device)
    pred_es, incert_es = predict_ensemble(models, image_es, device)
    pred_ed = keep_largest_component(pred_ed, classes=(3,))
    pred_es = keep_largest_component(pred_es, classes=(3,))
    if not ((pred_ed == 3).any() and (pred_es == 3).any()):
        raise ValueError("No left ventricle detected in the images: check that they are "
                         "short-axis cardiac MRI frames (ED and ES).")

    score_incert = (uncertainty_score(pred_ed, incert_ed)
                    + uncertainty_score(pred_es, incert_es)) / 2

    # 3. Biomarqueurs : on donne les masques PRÉDITS à summarize_patient
    info = dict(patient["info"])
    info.setdefault("Group", "inconnu")       # un nouveau patient n'a pas de groupe connu
    dossier = {"id": patient["id"], "info": info,
               "image_ed": image_ed, "gt_ed": pred_ed,
               "image_es": image_es, "gt_es": pred_es,
               "spacing": spacing}
    bio = add_derived_columns(pd.DataFrame([summarize_patient(dossier)]))

    # 4. Diagnostics
    diag_regles = predict_rules(bio.iloc[0])

    x = bio[FEATURES]
    probas = classifier.predict_proba(x)[0]
    classes = list(classifier.classes_)
    diag_ml = classes[probas.argmax()]
    confiance = float(probas.max())

    # 5. Explication du diagnostic ML
    contributions = explain_prediction(classifier, x, diag_ml)

        # Le deuxième diagnostic le plus probable, et ce qui pousse vers lui
    ordre = probas.argsort()[::-1]
    diag_alternatif = classes[ordre[1]]
    contributions_alternatif = explain_prediction(classifier, x, diag_alternatif)

    return {
        "id": patient["id"],
        "image_ed": image_ed, "image_es": image_es,
        "pred_ed": pred_ed, "pred_es": pred_es,
        "incert_ed": incert_ed, "incert_es": incert_es,
        "incertitude_segmentation": score_incert,
        "biomarqueurs": {k: v for k, v in bio.iloc[0].to_dict().items() if k != "groupe"},
        "diagnostic_regles": diag_regles,
        "diagnostic_ml": diag_ml,
        "probabilites": {c: float(p) for c, p in zip(classes, probas, strict=True)},
        "confiance": confiance,
        "a_confirmer": confiance < SEUIL_CONFIANCE,
        "contributions": contributions,
        "diagnostic_alternatif": diag_alternatif,
        "contributions_alternatif": contributions_alternatif,
    }
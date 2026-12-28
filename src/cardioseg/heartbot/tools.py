"""Outils de HeartBot : des fonctions en LECTURE SEULE sur le résultat d'une analyse.

Chaque outil reçoit `result` (le dictionnaire renvoyé par analyze_patient) et renvoie
des informations déjà interprétées (statut, sens, accord...) et arrondies.
HeartBot ne calcule jamais rien lui-même : il reformule ce que les outils renvoient.
"""
import math
import os
from pathlib import Path

from cardioseg.labels import (
    BIOMARKERS,
    DIAGNOSIS_LABELS,
    DIAGNOSIS_LABELS_FR,
    FEATURE_LABELS,
    FEATURE_LABELS_FR,
)
from cardioseg.pipeline import SEUIL_CONFIANCE

TOPICS = {
    "NOR": "nor.md",
    "DCM": "dcm.md",
    "HCM": "hcm.md",
    "MINF": "minf.md",
    "RV": "rv.md",
    "MEASURES": "mesures.md",
}


def _pourcent(p):
    """0.6812 -> 68 : des entiers, faciles à relire et à vérifier."""
    return round(100 * float(p))


INFOS_BIOMARQUEURS = {key: (unite, decimales, test, seuil)
                      for key, _, unite, decimales, test, seuil in BIOMARKERS}


STATUTS_FR = {"abnormal": "anormal", "normal": "normal", "unavailable": "non disponible",
              "no threshold used": "pas de seuil"}


def _statut(valeur, est_anormal):
    """Statut d'une valeur : c'est l'outil qui juge, jamais le LLM."""
    if valeur is None:
        return "unavailable"
    if est_anormal is None:
        return "no threshold used"
    return "abnormal" if est_anormal(valeur) else "normal"


def _valeur(x, decimales):
    """Arrondit, et remplace une valeur absente ou NaN par None."""
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else round(x, decimales)


# ---------------------------------------------------------------------------
# 1. Diagnostic
# ---------------------------------------------------------------------------
def get_diagnosis(result):
    """Diagnostic du classifieur, probabilités, confiance, alerte et avis des règles."""
    code = result["diagnostic_ml"]
    regles = result["diagnostic_regles"]
    probas = sorted(result["probabilites"].items(), key=lambda kv: kv[1], reverse=True)
    return {
        "diagnosis_code": code,
        "diagnosis_name": DIAGNOSIS_LABELS.get(code, code),
        "diagnosis_name_fr": DIAGNOSIS_LABELS_FR.get(code, code),
        "probabilities_percent": {c: _pourcent(p) for c, p in probas},
        "confidence_percent": _pourcent(result["confiance"]),
        "confidence_threshold_percent": _pourcent(SEUIL_CONFIANCE),
        "needs_confirmation": bool(result["a_confirmer"]),
        "rules_diagnosis_code": regles,
        "rules_diagnosis_name": DIAGNOSIS_LABELS.get(regles, regles),
        "rules_diagnosis_name_fr": DIAGNOSIS_LABELS_FR.get(regles, regles),
        "ml_and_rules_agree": code == regles,
        "note": "Decision support only: the diagnosis must be confirmed by a physician.",
    }


# ---------------------------------------------------------------------------
# 2. Biomarqueurs
# ---------------------------------------------------------------------------
def get_biomarkers(result):
    """Chaque biomarqueur avec sa valeur, son unité, son seuil et son statut."""
    bio = result["biomarqueurs"]
    lignes = []
    for key, label, unite, decimales, est_anormal, seuil in BIOMARKERS:
        valeur = _valeur(bio.get(key), decimales)
        lignes.append({"name": label, "name_fr": FEATURE_LABELS_FR.get(key, label),
                       "value": valeur, "unit": unite,
                       "abnormal_if": seuil, "status": _statut(valeur, est_anormal),
                       "status_fr": STATUTS_FR[_statut(valeur, est_anormal)]})
    return {
        "biomarkers": lignes,
        "note": "Thresholds are the ACDC dataset definitions used by CardioSeg.",
    }


# ---------------------------------------------------------------------------
# 3. Explication (SHAP)
# ---------------------------------------------------------------------------
def _facteurs(contributions, code, bio):
    """Contributions SHAP vers `code`, triées, avec le statut de chaque valeur."""
    facteurs = []
    for key, c in sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True):
        unite, decimales, est_anormal, seuil = INFOS_BIOMARQUEURS.get(key, ("", 2, None, None))
        valeur = _valeur(bio.get(key), decimales)
        facteurs.append({
            "feature": FEATURE_LABELS.get(key, key),
            "feature_fr": FEATURE_LABELS_FR.get(key, key),
            "patient_value": valeur,
            "unit": unite,
            "abnormal_if": seuil,
            "status": _statut(valeur, est_anormal),     # le statut est donné, pas déduit
            "status_fr": STATUTS_FR[_statut(valeur, est_anormal)],
            "contribution": round(float(c), 2),
            "direction": f"towards {code}" if c > 0 else f"away from {code}",
        })
    return facteurs


def get_explanation(result):
    """Contributions SHAP vers le diagnostic prédit ET vers le deuxième plus probable."""
    code = result["diagnostic_ml"]
    bio = result["biomarqueurs"]
    sortie = {
        "predicted_diagnosis": code,
        "factors": _facteurs(result["contributions"], code, bio),
    }
    alternatif = result.get("diagnostic_alternatif")
    if alternatif and result.get("contributions_alternatif"):
        sortie["alternative_diagnosis"] = alternatif
        sortie["alternative_factors"] = _facteurs(result["contributions_alternatif"],
                                                  alternatif, bio)
    sortie["note"] = (
        "SHAP contributions of a logistic regression (log-odds scale): larger absolute "
        "values weigh more. Contributions close to 0 have almost no effect. A factor can "
        "push towards a diagnosis even when its value is normal: use the given status to "
        "describe the value, and the direction to describe its effect. To explain a "
        "hesitation, compare the factors of the predicted and the alternative diagnoses.")
    return sortie


# ---------------------------------------------------------------------------
# 4. Qualité de la segmentation
# ---------------------------------------------------------------------------
def get_segmentation_quality(result):
    """Score d'incertitude de l'ensemble des 5 U-Net, et ce qu'on sait de sa fiabilité."""
    return {
        "uncertainty_score": _valeur(result["incertitude_segmentation"], 3),
        "test_set_range": "about 0.05 to 0.15 on the 50 test patients",
        "interpretation": (
            "Higher scores mean the 5 U-Nets disagree more on the contours. On the test "
            "set, the score was moderately associated with segmentation quality "
            "(Spearman rho = -0.43). No alert threshold has been validated, and the score "
            "cannot detect errors shared by all 5 models (for example a missed basal slice)."
        ),
    }


# ---------------------------------------------------------------------------
# 5. Performances et limites du modèle
# ---------------------------------------------------------------------------
def get_model_info(result=None):
    """Performances validées et limites connues (indépendant du patient)."""
    return {
        "intended_use": "Research prototype for decision support, not a medical device.",
        "training_data": "ACDC dataset: 100 training patients, 5 diagnostic groups.",
        "test_set": "50 patients never seen during development.",
        "diagnostic_accuracy_test_percent": 92,
        "diagnostic_accuracy_cross_validation_percent": 87,
        "clinical_rules_accuracy_test_percent": 82,
        "segmentation_dice_test": {
            "LV": {"end_diastole": 0.96, "end_systole": 0.91},
            "myocardium": {"end_diastole": 0.89, "end_systole": 0.90},
            "RV": {"end_diastole": 0.94, "end_systole": 0.88},
        },
        "biomarker_agreement": ("LV ejection fraction correlates at 0.97 with expert "
                                "values; RV ejection fraction at 0.89 (least reliable)."),
        "known_limitations": [
            "Only global measures: no regional wall motion and no late gadolinium "
            "enhancement, so dilated cardiomyopathy and previous infarction can be confused.",
            "Basal slices and atypical acquisitions are harder to segment.",
            "Small end-systolic cavities (hypertrophic cardiomyopathy) are segmented less "
            "precisely.",
            "Validated on a single-centre dataset only.",
        ],
    }


# ---------------------------------------------------------------------------
# 6. Fiches de connaissances
# ---------------------------------------------------------------------------
def _dossier_connaissances():
    return Path(os.environ.get("CARDIOSEG_KNOWLEDGE_DIR", "knowledge"))


def _est_validee(entete):
    """Vrai seulement si la ligne `statut:` de l'en-tête commence par VALIDÉ."""
    for ligne in entete.splitlines():
        if ligne.strip().lower().startswith("statut:"):
            valeur = ligne.split(":", 1)[1].strip().upper()
            return valeur.startswith(("VALIDÉ", "VALIDE"))
    return False


def search_guidelines(topic, knowledge_dir=None):
    """Renvoie la fiche validée d'un thème (NOR, DCM, HCM, MINF, RV, MEASURES).

    Les fiches encore en brouillon ne sont jamais renvoyées.
    """
    topic = str(topic).upper()
    if topic not in TOPICS:
        return {"available": False,
                "reason": f"Unknown topic. Available topics: {', '.join(TOPICS)}."}

    chemin = Path(knowledge_dir or _dossier_connaissances()) / TOPICS[topic]
    if not chemin.exists():
        return {"available": False, "reason": f"No reference sheet for {topic}."}

    texte = chemin.read_text(encoding="utf-8")
    entete, contenu = "", texte
    if texte.startswith("---"):
        _, entete, contenu = texte.split("---", 2)
    if not _est_validee(entete):
        return {"available": False,
                "reason": f"The reference sheet for {topic} has not been validated yet."}

    return {"available": True, "topic": topic, "content": contenu.strip()}

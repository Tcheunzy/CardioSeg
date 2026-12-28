"""Compte rendu de HeartBot, généré par du code à partir des outils (sans LLM).

Chaque chiffre vient directement d'un outil : le texte est exact par construction,
et identique à chaque génération.
"""
from cardioseg.heartbot.tools import (
    get_biomarkers,
    get_diagnosis,
    get_explanation,
    get_segmentation_quality,
)
from cardioseg.labels import DIAGNOSIS_LABELS, DIAGNOSIS_LABELS_FR

TEXTES = {
    "fr": {
        "titre": "Compte rendu CardioSeg",
        "diag": "Diagnostic proposé",
        "proba": "probabilité",
        "alternatif": "Deuxième hypothèse",
        "alerte": ("Confiance inférieure au seuil de {seuil} % : ce diagnostic doit être "
                   "confirmé par un cardiologue."),
        "regles": "Règles cliniques (critères ACDC)",
        "accord": "en accord avec le modèle",
        "desaccord": "en désaccord avec le modèle",
        "bio": "Biomarqueurs anormaux",
        "aucun": "Aucun biomarqueur au-delà des seuils utilisés.",
        "seuil": "anormal si",
        "facteurs": "Principaux facteurs vers",
        "valeur": "valeur",
        "poids": "poids",
        "seg": "Fiabilité de la segmentation",
        "seg_texte": ("Score d'incertitude : {score} (environ 0,05 à 0,15 sur les patients de "
                      "test). Aucun seuil d'alerte n'est validé, et ce score ne détecte pas les "
                      "erreurs communes aux 5 modèles."),
        "limites": "Limites",
        "limites_liste": [
            "Mesures globales uniquement : ni contraction segmentaire ni rehaussement tardif, "
            "d'où une confusion possible entre cardiomyopathie dilatée et séquelle d'infarctus.",
            "Coupes basales et acquisitions atypiques plus difficiles à segmenter.",
            "Validé sur un seul centre (jeu de données ACDC).",
        ],
        "fin": ("CardioSeg est une aide à la décision, en cours de recherche : il ne remplace "
                "pas l'avis du médecin."),
    },
    "en": {
        "titre": "CardioSeg report",
        "diag": "Proposed diagnosis",
        "proba": "probability",
        "alternatif": "Second hypothesis",
        "alerte": ("Confidence below the {seuil} % threshold: this diagnosis should be "
                   "confirmed by a cardiologist."),
        "regles": "Clinical rules (ACDC criteria)",
        "accord": "agrees with the model",
        "desaccord": "disagrees with the model",
        "bio": "Abnormal biomarkers",
        "aucun": "No biomarker beyond the thresholds used.",
        "seuil": "abnormal if",
        "facteurs": "Main factors towards",
        "valeur": "value",
        "poids": "weight",
        "seg": "Segmentation reliability",
        "seg_texte": ("Uncertainty score: {score} (about 0.05 to 0.15 on the test patients). "
                      "No alert threshold has been validated, and this score cannot detect "
                      "errors shared by the 5 models."),
        "limites": "Limitations",
        "limites_liste": [
            "Global measures only: no regional wall motion and no late gadolinium "
            "enhancement, so dilated cardiomyopathy and previous infarction can be confused.",
            "Basal slices and atypical acquisitions are harder to segment.",
            "Validated on a single centre (ACDC dataset).",
        ],
        "fin": "CardioSeg is a research decision-support tool: it does not replace a physician.",
    },
}


def _nombre(x, langue):
    """29.5 -> '29,5' en français ; None -> '—'."""
    if x is None:
        return "—"
    texte = f"{x:g}"
    return texte.replace(".", ",") if langue == "fr" else texte


def _facteurs(facteurs, langue, t, n=3):
    lignes = []
    for f in facteurs:
        if f["contribution"] <= 0:          # on ne garde que ce qui pousse VERS la classe
            continue
        nom = f["feature_fr"] if langue == "fr" else f["feature"]
        statut = f["status_fr"] if langue == "fr" else f["status"]
        lignes.append(f"- {nom} : {t['valeur']} {_nombre(f['patient_value'], langue)} "
                      f"{f['unit']} ({statut}), {t['poids']} {_nombre(f['contribution'], langue)}")
        if len(lignes) == n:
            break
    return lignes


def build_report(result, langue="fr", knowledge_dir=None):
    """Compte rendu markdown de l'analyse, en français ('fr') ou en anglais ('en')."""
    langue = langue if langue in TEXTES else "en"
    t = TEXTES[langue]
    d = get_diagnosis(result)
    b = get_biomarkers(result)
    e = get_explanation(result)
    s = get_segmentation_quality(result)

    nom = d["diagnosis_name_fr"] if langue == "fr" else d["diagnosis_name"]
    lignes = [f"## {t['titre']}", "", f"### {t['diag']}",
              f"**{nom}** ({d['diagnosis_code']}) : {t['proba']} {d['confidence_percent']} %"]

    autres = [c for c in d["probabilities_percent"] if c != d["diagnosis_code"]]
    if autres:
        alt = autres[0]
        nom_alt = (DIAGNOSIS_LABELS_FR if langue == "fr" else DIAGNOSIS_LABELS).get(alt, alt)
        lignes.append(f"{t['alternatif']} : {nom_alt} ({alt}), {t['proba']} "
                      f"{d['probabilities_percent'][alt]} %")
    if d["needs_confirmation"]:
        lignes += ["", f"> {t['alerte'].format(seuil=d['confidence_threshold_percent'])}"]

    regles = d["rules_diagnosis_name_fr"] if langue == "fr" else d["rules_diagnosis_name"]
    accord = t["accord"] if d["ml_and_rules_agree"] else t["desaccord"]
    lignes += ["", f"### {t['regles']}", f"{regles} ({d['rules_diagnosis_code']}), {accord}."]

    lignes += ["", f"### {t['bio']}"]
    anormaux = [x for x in b["biomarkers"] if x["status"] == "abnormal"]
    for x in anormaux:
        nom_bio = x["name_fr"] if langue == "fr" else x["name"]
        lignes.append(f"- {nom_bio} : {_nombre(x['value'], langue)} {x['unit']} "
                      f"({t['seuil']} {x['abnormal_if']})")
    if not anormaux:
        lignes.append(t["aucun"])

    lignes += ["", f"### {t['facteurs']} {e['predicted_diagnosis']}"]
    lignes += _facteurs(e["factors"], langue, t)
    if "alternative_factors" in e:
        lignes += ["", f"### {t['facteurs']} {e['alternative_diagnosis']}"]
        lignes += _facteurs(e["alternative_factors"], langue, t)

    score = _nombre(s["uncertainty_score"], langue)
    lignes += ["", f"### {t['seg']}", t["seg_texte"].format(score=score)]
    lignes += ["", f"### {t['limites']}"] + [f"- {x}" for x in t["limites_liste"]]
    lignes += ["", f"*{t['fin']}*"]
    return "\n".join(lignes)

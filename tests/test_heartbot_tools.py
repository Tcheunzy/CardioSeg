"""Tests des outils de HeartBot (src/cardioseg/heartbot/tools.py), sans LLM."""
import pytest

from cardioseg.heartbot.tools import (
    get_biomarkers,
    get_diagnosis,
    get_explanation,
    get_model_info,
    get_segmentation_quality,
    search_guidelines,
)


@pytest.fixture
def result():
    """Un résultat d'analyse au format d'analyze_patient (valeurs de patient101)."""
    return {
        "diagnostic_ml": "MINF",
        "diagnostic_regles": "DCM",
        "probabilites": {"DCM": 0.2804, "HCM": 0.001, "MINF": 0.6812, "NOR": 0.0344,
                         "RV": 0.004},
        "confiance": 0.6812,
        "a_confirmer": True,
        "incertitude_segmentation": 0.0502,
        "biomarqueurs": {"fe_vg": 29.503, "vol_vg_ed_idx": 112.34, "fe_vd": 48.97,
                         "vol_vd_ed_idx": 70.7, "masse_myo_idx": 68.8,
                         "rapport_masse_myo_vol_vg": 0.613, "vol_vg_ed": 222.36,
                         "masse_myo": float("nan")},
        "contributions": {"fe_vg": 1.3213, "vol_vg_ed_idx": -0.0211, "fe_vd": 0.21,
                          "vol_vd_ed_idx": 0.2087, "masse_myo_idx": 0.01,
                          "rapport_masse_myo_vol_vg": 0.05},
    }


# ---------- get_diagnosis ----------

def test_diagnosis_noms_et_accord(result):
    d = get_diagnosis(result)
    assert d["diagnosis_name"] == "Previous myocardial infarction"
    assert d["rules_diagnosis_name"] == "Dilated cardiomyopathy"
    assert d["ml_and_rules_agree"] is False
    assert d["needs_confirmation"] is True


def test_diagnosis_pourcentages_entiers_et_tries(result):
    d = get_diagnosis(result)
    assert d["confidence_percent"] == 68
    assert d["confidence_threshold_percent"] == 70
    assert list(d["probabilities_percent"]) == ["MINF", "DCM", "NOR", "RV", "HCM"]
    assert d["probabilities_percent"]["MINF"] == 68


# ---------- get_biomarkers ----------

def _par_nom(sortie):
    return {b["name"]: b for b in sortie["biomarkers"]}


def test_biomarkers_statuts(result):
    b = _par_nom(get_biomarkers(result))
    assert b["LV ejection fraction"]["status"] == "abnormal"          # 29,5 < 40
    assert b["LV ejection fraction"]["value"] == 29.5                 # arrondi
    assert b["LV end-diastolic volume (indexed)"]["status"] == "abnormal"   # 112 > 100
    assert b["RV ejection fraction"]["status"] == "normal"            # 49 > 40
    assert b["LV end-diastolic volume"]["status"] == "no threshold used"


def test_biomarkers_valeur_absente_ou_nan(result):
    b = _par_nom(get_biomarkers(result))
    assert b["Myocardial mass"]["value"] is None                      # NaN
    assert b["Myocardial mass"]["status"] == "unavailable"
    assert b["Body surface area"]["status"] == "unavailable"          # clé absente


# ---------- get_explanation ----------

def test_explanation_triee_par_importance(result):
    e = get_explanation(result)
    assert e["factors"][0]["feature"] == "LV ejection fraction"       # la plus forte
    assert e["factors"][0]["contribution"] == 1.32


def test_explanation_sens_des_contributions(result):
    facteurs = {f["feature"]: f for f in get_explanation(result)["factors"]}
    assert facteurs["LV ejection fraction"]["direction"] == "towards MINF"
    assert facteurs["LV end-diastolic volume (indexed)"]["direction"] == "away from MINF"


# ---------- get_segmentation_quality et get_model_info ----------

def test_segmentation_quality(result):
    q = get_segmentation_quality(result)
    assert q["uncertainty_score"] == 0.05
    assert "No alert threshold" in q["interpretation"]


def test_segmentation_quality_nan(result):
    result["incertitude_segmentation"] = float("nan")
    assert get_segmentation_quality(result)["uncertainty_score"] is None


def test_model_info_contient_les_limites():
    info = get_model_info()
    assert info["diagnostic_accuracy_test_percent"] == 92
    assert len(info["known_limitations"]) >= 3


# ---------- search_guidelines ----------

def _fiche(dossier, nom, statut):
    (dossier / nom).write_text(
        f"---\ntheme: X\nstatut: {statut}\n---\n\n# Titre\nContenu de la fiche.\n",
        encoding="utf-8")


def test_guidelines_fiche_validee(tmp_path):
    _fiche(tmp_path, "dcm.md", "VALIDÉ le 2027-01-05")
    g = search_guidelines("dcm", knowledge_dir=tmp_path)
    assert g["available"] is True
    assert "Contenu de la fiche" in g["content"]
    assert "statut" not in g["content"]                               # en-tête retiré


@pytest.mark.parametrize("statut", ["BROUILLON — à vérifier", "non validé"])
def test_guidelines_fiche_non_validee_refusee(tmp_path, statut):
    _fiche(tmp_path, "dcm.md", statut)
    assert search_guidelines("DCM", knowledge_dir=tmp_path)["available"] is False


def test_guidelines_theme_inconnu(tmp_path):
    g = search_guidelines("cancer", knowledge_dir=tmp_path)
    assert g["available"] is False
    assert "Unknown topic" in g["reason"]


def test_diagnosis_nom_francais(result):
    d = get_diagnosis(result)
    assert d["diagnosis_name_fr"] == "Séquelle d'infarctus du myocarde"
    assert d["rules_diagnosis_name_fr"] == "Cardiomyopathie dilatée"


def test_explanation_donne_le_statut_de_chaque_valeur(result):
    # La FE du VD (49 %) pousse vers MINF, mais sa valeur est NORMALE :
    # l'outil doit le dire, pour que le LLM ne la décrive pas comme « basse »
    facteurs = {f["feature"]: f for f in get_explanation(result)["factors"]}
    fe_vd = facteurs["RV ejection fraction"]
    assert fe_vd["direction"] == "towards MINF"
    assert fe_vd["status"] == "normal"
    assert fe_vd["unit"] == "%"
    assert facteurs["LV ejection fraction"]["status"] == "abnormal"


def test_noms_francais_des_biomarqueurs(result):
    b = _par_nom(get_biomarkers(result))
    assert b["RV ejection fraction"]["name_fr"] == "Fraction d'éjection du VD"


def test_explanation_avec_diagnostic_alternatif(result):
    result["diagnostic_alternatif"] = "DCM"
    result["contributions_alternatif"] = {"vol_vg_ed_idx": 1.9, "fe_vg": 1.1, "fe_vd": -0.4}
    e = get_explanation(result)
    assert e["alternative_diagnosis"] == "DCM"
    premier = e["alternative_factors"][0]
    assert premier["feature_fr"] == "Volume télédiastolique du VG indexé"
    assert premier["direction"] == "towards DCM"
    assert premier["status"] == "abnormal"


def test_explanation_sans_alternatif(result):
    assert "alternative_factors" not in get_explanation(result)


def test_statuts_en_francais(result):
    b = _par_nom(get_biomarkers(result))
    assert b["LV ejection fraction"]["status_fr"] == "anormal"
    assert b["Myocardial mass"]["status_fr"] == "non disponible"

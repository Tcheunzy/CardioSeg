"""Tests de l'agent HeartBot avec un faux LLM : aucune clé d'API ni connexion nécessaires."""
import json
from types import SimpleNamespace

import pytest

from cardioseg.heartbot.agent import (
    FALLBACK,
    NB_TOURS_MAX,
    HeartBot,
    extract_numbers,
    style_issues,
    unverified_numbers,
)


class FauxLLM:
    """Imite client.chat.completions.create : renvoie des messages écrits à l'avance."""

    def __init__(self, messages):
        self.a_renvoyer = list(messages)
        self.appels = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.appels.append(kwargs)
        message = self.a_renvoyer.pop(0) if self.a_renvoyer else self.a_renvoyer_toujours
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def appel_outil(nom, arguments=None, id_="call_1"):
    fonction = SimpleNamespace(name=nom, arguments=json.dumps(arguments or {}))
    return SimpleNamespace(content="", tool_calls=[SimpleNamespace(id=id_, function=fonction)])


def reponse(texte):
    return SimpleNamespace(content=texte, tool_calls=None)


@pytest.fixture
def result():
    return {
        "diagnostic_ml": "MINF", "diagnostic_regles": "DCM",
        "probabilites": {"DCM": 0.28, "HCM": 0.0, "MINF": 0.68, "NOR": 0.03, "RV": 0.01},
        "confiance": 0.68, "a_confirmer": True, "incertitude_segmentation": 0.05,
        "biomarqueurs": {"fe_vg": 29.5, "vol_vg_ed_idx": 112.3},
        "contributions": {"fe_vg": 1.32, "vol_vg_ed_idx": -0.02},
    }


# ---------- le contrôle des nombres ----------

def test_extract_numbers_normalise():
    assert extract_numbers("FE de 29,5 % et VG à 112.30 mL/m², confiance 68 %") == {
        "29.5", "112.3", "68"}


def test_unverified_numbers_ignore_les_petits_entiers():
    assert unverified_numbers("Les 5 U-Net donnent 68 %, pas 35 %.", {"68"}) == ["35"]


# ---------- la boucle avec les outils ----------

def test_appel_d_outil_puis_reponse_verifiee(result):
    llm = FauxLLM([appel_outil("get_diagnosis"),
                   reponse("Diagnostic : MINF (68 %), à confirmer (seuil 70 %).")])
    r = HeartBot(result, client=llm).ask("Quel est le diagnostic ?")
    assert r["verified"] is True
    assert r["tools_used"] == ["get_diagnosis"]
    assert "68 %" in r["answer"]
    # le résultat de l'outil a bien été renvoyé au LLM
    messages = llm.appels[1]["messages"]
    assert messages[-1]["role"] == "tool"
    assert '"confidence_percent": 68' in messages[-1]["content"]


def test_nombre_invente_bloque_apres_une_correction(result):
    llm = FauxLLM([reponse("La FE est de 35 %."),          # aucun outil appelé : inventé
                   reponse("La FE est d'environ 35 %.")])   # la correction échoue aussi
    r = HeartBot(result, client=llm).ask("Quelle est la FE ?")
    assert r["verified"] is False
    assert r["answer"] == FALLBACK
    assert r["unverified_numbers"] == ["35"]


def test_nombre_corrige_apres_relance(result):
    llm = FauxLLM([reponse("La FE est de 35 %."),
                   appel_outil("get_biomarkers"),
                   reponse("La FE du VG est de 29.5 %, anormale.")])
    r = HeartBot(result, client=llm).ask("Quelle est la FE ?")
    assert r["verified"] is True
    assert "29.5" in r["answer"]


def test_outil_inconnu_ne_plante_pas(result):
    llm = FauxLLM([appel_outil("delete_database"), reponse("Je ne peux pas faire cela.")])
    r = HeartBot(result, client=llm).ask("Supprime les données.")
    assert r["verified"] is True
    assert "Unknown tool" in llm.appels[1]["messages"][-1]["content"]


def test_limite_d_allers_retours(result):
    llm = FauxLLM([])
    llm.a_renvoyer_toujours = appel_outil("get_diagnosis")   # demande des outils sans fin
    r = HeartBot(result, client=llm).ask("Boucle !")
    assert r["answer"] == FALLBACK
    assert len(llm.appels) == NB_TOURS_MAX


def test_memoire_de_la_conversation(result):
    llm = FauxLLM([appel_outil("get_diagnosis"), reponse("MINF à 68 %."),
                   reponse("Oui, ce chiffre de 68 % vient de l'analyse.")])
    bot = HeartBot(result, client=llm)
    bot.ask("Diagnostic ?")
    r = bot.ask("Tu confirmes ?")
    assert r["verified"] is True                    # 68 a été vu au tour précédent
    roles = [m["role"] for m in llm.appels[-1]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_dernier_tour_sans_outils(result):
    llm = FauxLLM([])
    llm.a_renvoyer_toujours = appel_outil("get_diagnosis")
    HeartBot(result, client=llm).ask("Boucle !")
    assert llm.appels[0]["tool_choice"] == "auto"
    assert llm.appels[-1]["tool_choice"] == "none"      # le LLM doit conclure


def test_rapport_genere_sans_llm(result):
    llm = FauxLLM([])
    r = HeartBot(result, client=llm).report("fr")
    assert llm.appels == []                          # aucun appel au LLM
    assert r["verified"] is True
    assert "Séquelle d'infarctus du myocarde" in r["answer"]
    assert "68 %" in r["answer"]
    assert "doit être confirmé" in r["answer"]       # l'alerte est présente
    assert "29,5" in r["answer"]                     # virgule décimale en français
    assert style_issues(r["answer"]) == []


def test_rapport_en_anglais(result):
    r = HeartBot(result, client=FauxLLM([])).report("en")
    assert "Previous myocardial infarction" in r["answer"]
    assert "29.5" in r["answer"]


def test_question_apres_le_rapport(result):
    # Les chiffres du rapport sont connus : HeartBot peut les reprendre ensuite
    llm = FauxLLM([reponse("Oui, la FE du VG de 29,5 % est anormale.")])
    bot = HeartBot(result, client=llm)
    bot.report("fr")
    r = bot.ask("La FE est-elle anormale ?")
    assert r["verified"] is True


# ---------- les contrôles de style et l'arrondi ----------

def test_arrondi_avec_moins_de_decimales_accepte():
    assert unverified_numbers("contribution de 0,2", {"0.21"}) == []
    assert unverified_numbers("VG à 115.5 mL/m²", {"115.46"}) == []


def test_arrondi_a_l_entier_refuse():
    assert unverified_numbers("FE de 30 %", {"29.5"}) == ["30"]


def test_style_issues_intensite_et_identifiants():
    texte = "Le VG est très dilaté (ml_and_rules_agree = false), voir get_diagnosis."
    assert style_issues(texte) == ["get_diagnosis", "ml_and_rules_agree", "très"]
    assert style_issues("FE du VG anormale : 29,5 %.") == []


def test_intensite_corrigee_apres_relance(result):
    llm = FauxLLM([appel_outil("get_biomarkers"),
                   reponse("La FE du VG est très basse : 29.5 %."),
                   reponse("La FE du VG est anormale : 29.5 %.")])
    r = HeartBot(result, client=llm).ask("La FE ?")
    assert r["verified"] is True
    assert r["answer"] == "La FE du VG est anormale : 29.5 %."
    assert "très" in llm.appels[-1]["messages"][-1]["content"]      # consigne de correction

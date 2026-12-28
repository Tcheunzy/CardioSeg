"""HeartBot : l'agent conversationnel de CardioSeg (LLM + appel d'outils).

Principe de sécurité : le LLM ne calcule rien. Il appelle des outils en lecture seule
(heartbot/tools.py), puis reformule ce qu'ils renvoient. Chaque nombre de sa réponse
finale est vérifié : il doit provenir d'un outil (ou de la question du médecin).
"""
import json
import os
import re

from cardioseg.heartbot.report import build_report
from cardioseg.heartbot.tools import (
    TOPICS,
    get_biomarkers,
    get_diagnosis,
    get_explanation,
    get_model_info,
    get_segmentation_quality,
    search_guidelines,
)

# Valeurs par défaut ; le .env peut les remplacer (LLM_BASE_URL, LLM_MODEL).
# Elles sont lues au moment de créer l'agent, donc APRÈS le load_dotenv() du programme.
LLM_BASE_URL_DEFAUT = "https://api.groq.com/openai/v1"
LLM_MODEL_DEFAUT = "openai/gpt-oss-120b"
NB_TOURS_MAX = 8  # garde-fou : nombre maximal d'allers-retours avec les outils

SYSTEM_PROMPT = """You are HeartBot, the assistant of CardioSeg, a research prototype that \
analyses cardiac cine MRI (segmentation, biomarkers, diagnosis among NOR, DCM, HCM, MINF, RV).
You talk to physicians about ONE analysed patient.

Strict rules:
1. Every patient-specific fact must come from a tool call. Call the tools you need before answering.
2. Never invent, estimate, round differently or compute a number. Copy numbers exactly as the \
tools return them (you may add a unit or a % sign). You never do arithmetic.
3. Never describe a value as high, low, normal, abnormal, dilated or reduced unless a tool \
gives its status; then use exactly that status, without adding any intensity word \
(very, strongly, slightly, markedly...). A factor can push towards a diagnosis while its value \
is normal: keep "status" (the value) and "direction" (its effect) separate.
4. Use the names given by the tools: diagnosis_name / name / feature / status in English, \
diagnosis_name_fr / name_fr / feature_fr / status_fr in French. Never translate or abbreviate them \
yourself. To explain a hesitation between two diagnoses, compare factors and \
alternative_factors from get_explanation; contributions close to 0 are negligible.
5. Statements about reliability or limitations must come from get_segmentation_quality or \
get_model_info: call these tools when you mention them. Never write tool names or field names \
(such as confidence_percent) in your answer: the physician does not know them.
6. Medical background (definitions, criteria, complementary exams) may only come from \
search_guidelines. If it returns available=false, say that the reference sheet is not \
available; do not answer from your own medical knowledge.
7. Never recommend a treatment, a drug or a dose. Refer clinical decisions to the physician.
8. If needs_confirmation is true, say clearly that the diagnosis must be confirmed.
9. Present CardioSeg as decision support, never as a definitive diagnosis.
10. Answer in the language of the physician's question (French or English), concisely, \
with short paragraphs or bullet points.
11. If a question is outside the scope of the tools, say so."""

FALLBACK = ("I could not produce an answer whose figures are all verified by the analysis "
            "tools. Please rephrase your question, or read the results panels directly.")


def _outil_sans_argument(description):
    return {"type": "function",
            "function": {"name": "", "description": description,
                         "parameters": {"type": "object", "properties": {}}}}


TOOLS_SCHEMA = []
for _nom, _description in [
    ("get_diagnosis", "Diagnosis of the classifier: class probabilities, confidence, "
                      "low-confidence alert, clinical rules opinion and agreement."),
    ("get_biomarkers", "Cardiac biomarkers (volumes, ejection fractions, mass) with unit, "
                       "threshold and status (normal / abnormal)."),
    ("get_explanation", "SHAP explanation: which biomarkers pushed the model towards or away "
                        "from the predicted diagnosis, ordered by importance."),
    ("get_segmentation_quality", "Uncertainty score of the segmentation and what is known "
                                 "about its reliability."),
    ("get_model_info", "Validated performance of CardioSeg and its known limitations."),
]:
    _outil = _outil_sans_argument(_description)
    _outil["function"]["name"] = _nom
    TOOLS_SCHEMA.append(_outil)

TOOLS_SCHEMA.append({
    "type": "function",
    "function": {
        "name": "search_guidelines",
        "description": "Validated reference sheet (definition, criteria, complementary exams, "
                       "sources) for a diagnostic group or for the measurements.",
        "parameters": {
            "type": "object",
            "properties": {"topic": {"type": "string", "enum": list(TOPICS)}},
            "required": ["topic"],
        },
    },
})


# ---------------------------------------------------------------------------
# Contrôles automatiques de la réponse finale
# ---------------------------------------------------------------------------
NOMBRE = re.compile(r"\d+(?:[.,]\d+)?")
PETITS_ENTIERS = {str(i) for i in range(11)}   # « 5 U-Nets », listes numérotées...
INTENSITE = re.compile(
    r"\b(très|fortement|extrêmement|nettement|sévèrement|massivement|"
    r"very|strongly|extremely|markedly|severely|highly|massively)\b", re.IGNORECASE)
IDENTIFIANT = re.compile(r"\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b")    # get_diagnosis, fe_vg...


def extract_numbers(texte):
    """Tous les nombres d'un texte, normalisés : '29,50' -> '29.5', '68.0' -> '68'."""
    nombres = set()
    for brut in NOMBRE.findall(str(texte)):
        valeur = float(brut.replace(",", "."))
        nombres.add(f"{valeur:g}")
    return nombres


def _arrondi_d_un_nombre_autorise(nombre, autorises):
    """Vrai si `nombre` est une valeur autorisée arrondie avec moins de décimales
    (0.21 -> 0.2 ou 115.46 -> 115.5). Un arrondi à l'entier n'est pas accepté."""
    if "." not in nombre:
        return False
    decimales = len(nombre.split(".")[1])
    valeur = float(nombre)
    return any(round(float(a), decimales) == valeur for a in autorises)


def unverified_numbers(reponse, autorises):
    """Les nombres de la réponse qui ne viennent ni des outils ni de la question."""
    suspects = extract_numbers(reponse) - autorises - PETITS_ENTIERS
    return sorted(n for n in suspects if not _arrondi_d_un_nombre_autorise(n, autorises))


def style_issues(reponse):
    """Mots d'intensité et identifiants techniques, interdits dans une réponse au médecin."""
    problemes = {m.group(0).lower() for m in INTENSITE.finditer(reponse)}
    problemes |= set(IDENTIFIANT.findall(reponse))
    return sorted(problemes)


# ---------------------------------------------------------------------------
# L'agent
# ---------------------------------------------------------------------------
class HeartBot:
    """Un agent par analyse : il ne peut lire que le résultat qu'on lui donne."""

    def __init__(self, result, client=None, model=None, knowledge_dir=None):
        self.result = result
        self.model = model or os.getenv("LLM_MODEL", LLM_MODEL_DEFAUT)
        self.knowledge_dir = knowledge_dir
        self._client = client
        self.history = []             # questions et réponses finales des tours précédents
        self.allowed = set()          # nombres vus dans les sorties d'outils

    # -- le client LLM n'est créé qu'au premier besoin (les tests n'en ont pas) --
    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=os.getenv("LLM_BASE_URL", LLM_BASE_URL_DEFAUT),
                                  api_key=os.environ["GROQ_API_KEY"])
        return self._client

    def _run_tool(self, nom, arguments):
        """Exécute un outil demandé par le LLM. Seuls les 6 outils connus sont permis."""
        outils = {
            "get_diagnosis": lambda: get_diagnosis(self.result),
            "get_biomarkers": lambda: get_biomarkers(self.result),
            "get_explanation": lambda: get_explanation(self.result),
            "get_segmentation_quality": lambda: get_segmentation_quality(self.result),
            "get_model_info": lambda: get_model_info(),
            "search_guidelines": lambda: search_guidelines(
                arguments.get("topic", ""), knowledge_dir=self.knowledge_dir),
        }
        if nom not in outils:
            return {"error": f"Unknown tool '{nom}'."}
        return outils[nom]()

    def _complete(self, messages, outils_permis=True):
        # Au dernier tour, on interdit les outils : le LLM doit répondre avec ce qu'il a
        reponse = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=TOOLS_SCHEMA,
            tool_choice="auto" if outils_permis else "none", temperature=0.1)
        return reponse.choices[0].message

    def _boucle(self, messages, outils_utilises):
        """Allers-retours LLM <-> outils, jusqu'à une réponse finale (ou la limite)."""
        for tour in range(NB_TOURS_MAX):
            message = self._complete(messages, outils_permis=tour < NB_TOURS_MAX - 1)
            if not message.tool_calls:
                return message.content or ""

            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.function.name,
                                             "arguments": tc.function.arguments or "{}"}}
                               for tc in message.tool_calls],
            })
            for tc in message.tool_calls:
                try:
                    arguments = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                if not isinstance(arguments, dict):     # ex. le LLM envoie "null"
                    arguments = {}
                sortie = self._run_tool(tc.function.name, arguments)
                outils_utilises.append(tc.function.name)
                texte = json.dumps(sortie, ensure_ascii=False)
                self.allowed |= extract_numbers(texte)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": texte})
        return None                                      # limite atteinte

    def ask(self, question):
        """Pose une question à HeartBot. Renvoie la réponse et le résultat des contrôles."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *self.history,
                    {"role": "user", "content": question}]
        outils_utilises = []
        autorises = self.allowed | extract_numbers(question)

        def controler(texte):
            if not texte:
                return [], []
            return (unverified_numbers(texte, self.allowed | autorises), style_issues(texte))

        reponse = self._boucle(messages, outils_utilises)
        douteux, style = controler(reponse)

        # Une seule chance de se corriger, avec la liste précise des problèmes
        if reponse and (douteux or style):
            consignes = []
            if douteux:
                consignes.append(f"These numbers are not in the tool outputs: "
                                 f"{', '.join(douteux)}. Use only numbers returned by the tools.")
            if style:
                consignes.append(f"Remove these words: {', '.join(style)}. No intensity words, "
                                 "and never mention tool or field names to the physician.")
            messages += [{"role": "assistant", "content": reponse},
                         {"role": "user", "content": "Rewrite your answer. " + " ".join(consignes)}]
            reponse = self._boucle(messages, outils_utilises)
            douteux, style = controler(reponse)

        verifie = bool(reponse) and not douteux and not style
        if not verifie:
            reponse = FALLBACK

        self.history += [{"role": "user", "content": question},
                         {"role": "assistant", "content": reponse}]
        return {"answer": reponse, "verified": verifie, "unverified_numbers": douteux,
                "style_issues": style, "tools_used": outils_utilises}

    def report(self, langue="fr"):
        """Compte rendu structuré, généré par du code (pas par le LLM) à partir des outils.

        Il est identique à chaque appel et ses chiffres sont exacts par construction.
        Il est ajouté à la conversation, pour que le médecin puisse poser des questions dessus.
        """
        texte = build_report(self.result, langue, knowledge_dir=self.knowledge_dir)
        self.allowed |= extract_numbers(texte)
        demande = "Compte rendu de l'analyse" if langue == "fr" else "Analysis report"
        self.history += [{"role": "user", "content": demande},
                         {"role": "assistant", "content": texte}]
        return {"answer": texte, "verified": True, "unverified_numbers": [], "style_issues": [],
                "tools_used": ["get_diagnosis", "get_biomarkers", "get_explanation",
                               "get_segmentation_quality", "get_model_info"]}

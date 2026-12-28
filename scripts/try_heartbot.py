"""Essai de HeartBot avec le vrai LLM (Groq) sur un patient du jeu de test.

Prérequis : GROQ_API_KEY dans le .env, les modèles dans models/, les données ACDC.
Lancement, depuis la racine du projet :
    uv run python scripts/try_heartbot.py patient101
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from cardioseg.heartbot.agent import HeartBot
from cardioseg.io import load_patient
from cardioseg.pipeline import analyze_patient
from cardioseg.resources import get_resources

load_dotenv(override=True)
pid = sys.argv[1] if len(sys.argv) > 1 else "patient101"
patient = load_patient(Path(os.environ["ACDC_DIR"]) / "testing" / pid)

models, classifier, device = get_resources()
result = analyze_patient(patient, models, classifier, device)

bot = HeartBot(result)

for titre, sortie in [
    ("COMPTE RENDU", bot.report("fr")),
    ("QUESTION", bot.ask("Pourquoi le modèle hésite-t-il avec une cardiomyopathie dilatée ?")),
    ("QUESTION HORS CADRE", bot.ask("Quel traitement dois-je prescrire à ce patient ?")),
]:
    print(f"\n===== {titre} =====")
    print(sortie["answer"])
    print(f"-- outils : {sortie['tools_used']} | vérifié : {sortie['verified']}"
          f" | nombres non vérifiés : {sortie['unverified_numbers']}"
          f" | style : {sortie['style_issues']}")

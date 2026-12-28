"""Affiche les modèles actuellement disponibles avec ta clé Groq.

Lancement, depuis la racine du projet :
    uv run python scripts/list_llm_models.py
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)
client = OpenAI(base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                api_key=os.environ["GROQ_API_KEY"])
for nom in sorted(m.id for m in client.models.list().data):
    print(nom)

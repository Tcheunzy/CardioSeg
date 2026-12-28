"""Point d'entrée du service : l'API FastAPI + l'interface Dash dans un seul serveur.

Lancement (depuis la racine du projet) :
    uv run uvicorn main:server --port 7860

    http://127.0.0.1:7860/docs     documentation interactive de l'API
    http://127.0.0.1:7860/app/     interface Dash
"""
import os
import sys
from pathlib import Path

from a2wsgi import WSGIMiddleware
from fastapi.responses import RedirectResponse

# L'interface Dash doit savoir qu'elle est servie sous /app/ (avant son import)
os.environ.setdefault("DASH_PREFIX", "/app/")
sys.path.insert(0, str(Path(__file__).parent / "app"))

import app as dash_module  # noqa: E402  (le fichier app/app.py)
from cardioseg.api import api  # noqa: E402

api.mount("/app", WSGIMiddleware(dash_module.app.server))


@api.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/app/")


server = api
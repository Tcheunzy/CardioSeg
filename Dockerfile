# Image de production de CardioSeg : API FastAPI + interface Dash, sur processeur.
# Construction :  docker build -t cardioseg .
# Lancement :     docker run -p 7860:7860 cardioseg   puis http://localhost:7860

FROM python:3.12-slim

# uv, copié depuis son image officielle (plus rapide que pip install uv)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Hugging Face Spaces exécute les conteneurs avec l'utilisateur d'identifiant 1000.
# On travaille directement avec cet utilisateur : plus besoin de chown à la fin.
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app

# Dépôt du Hugging Face Hub qui contient les modèles entraînés
ARG HF_MODEL_REPO=Tcheunzy/cardioseg-models

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PATH="/home/user/app/.venv/bin:$PATH" \
    CARDIOSEG_MODELS_DIR=/home/user/app/models

# 1. Les dépendances d'abord : cette couche reste en cache tant que
#    pyproject.toml et uv.lock ne changent pas (reconstructions rapides)
COPY --chown=user pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# 2. Les modèles, téléchargés depuis le Hub (ils ne sont pas dans git)
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download(repo_id='${HF_MODEL_REPO}', local_dir='models', \
allow_patterns=['unet_fold*.pt', 'classifieur_logreg.joblib'])"

# 3. Puis le code
COPY --chown=user src ./src
COPY --chown=user app ./app
COPY --chown=user main.py ./
COPY --chown=user knowledge/ ./knowledge/
ENV CARDIOSEG_KNOWLEDGE_DIR=/home/user/app/knowledge
RUN uv sync --frozen --no-dev

EXPOSE 7860

# Vérifie toutes les 30 s que l'API répond
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"

CMD ["uvicorn", "main:server", "--host", "0.0.0.0", "--port", "7860"]

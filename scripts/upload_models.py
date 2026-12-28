"""Envoie les modèles entraînés de CardioSeg sur le Hugging Face Hub.

Prérequis : être connecté avec `uv run hf auth login` (jeton de type Write).
Lancement, depuis la racine du projet :
    uv run python scripts/upload_models.py
"""
from pathlib import Path

from huggingface_hub import HfApi

NOM_DEPOT = "cardioseg-models"
PRIVE = False          
DOSSIER = Path("models")
FICHIERS = ["unet_fold*.pt", "classifieur_logreg.joblib"]


def main():
    api = HfApi()
    utilisateur = api.whoami()["name"]          
    repo_id = f"{utilisateur}/{NOM_DEPOT}"

    manquants = [f"unet_fold{k}.pt" for k in range(5)
                 if not (DOSSIER / f"unet_fold{k}.pt").exists()]
    if not (DOSSIER / "classifieur_logreg.joblib").exists():
        manquants.append("classifieur_logreg.joblib")
    if manquants:
        raise SystemExit(f"Fichiers absents de {DOSSIER}/ : {manquants}")

    api.create_repo(repo_id, repo_type="model", private=PRIVE, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=DOSSIER,
        allow_patterns=FICHIERS,
        commit_message="Upload CardioSeg models (5 U-Nets + logistic regression)",
    )
    print(f"Modèles envoyés : https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()

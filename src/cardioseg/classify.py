import pandas as pd
from sklearn.base import clone


def cross_val_classify(model, bio_train, bio_eval, folds_df, features):
    """Validation croisée d'un classifieur, avec les mêmes plis que les U-Net.

    Reçoit : un classifieur scikit-learn (non entraîné), les biomarqueurs sur
             lesquels apprendre et ceux sur lesquels prédire (mêmes 100 patients),
             le tableau des plis, et la liste des variables.
    Renvoie : un DataFrame de 100 lignes (id, fold, y_true, y_pred, proba_*).
    """
    train = bio_train.merge(folds_df[["id", "fold"]], on="id")
    evalu = bio_eval.merge(folds_df[["id", "fold"]], on="id")

    morceaux = []
    for fold in sorted(folds_df["fold"].unique()):
        tr = train[train["fold"] != fold]    # apprendre : 80 patients
        va = evalu[evalu["fold"] == fold]    # prédire : 20 patients

        m = clone(model)                     # copie vierge à chaque pli
        m.fit(tr[features], tr["groupe"])

        res = pd.DataFrame({
            "id": va["id"].values,
            "fold": fold,
            "y_true": va["groupe"].values,
            "y_pred": m.predict(va[features]),
        })
        probas = m.predict_proba(va[features])        # (20, 5)
        for i, classe in enumerate(m.classes_):
            res[f"proba_{classe}"] = probas[:, i]

        morceaux.append(res)

    return pd.concat(morceaux, ignore_index=True)    # 100 lignes
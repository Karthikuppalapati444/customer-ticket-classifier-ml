"""Chained multi-stage classification (y2 -> y3 -> y4) with honest evaluation.

Each stage is scored on tickets the models have NOT seen during training,
using stratified k-fold cross-validation (the dataset is small, so a single
80/20 split would give very noisy scores).

Chaining:
  * Training: stage 2 gets the TRUE y2 as an extra feature, stage 3 gets the TRUE y2 and y3.
  * Testing:  stage 2 gets the PREDICTED y2, stage 3 gets the PREDICTED y2 and y3,
              exactly as it would work on a new ticket.
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from model.randomforest import RandomForest

STAGES = [("y2", "Intent"), ("y3", "Tone"), ("y4", "Resolution")]
N_SPLITS = 5


def _encode(labels, classes):
    """Map label strings to integer codes using a fixed class list (unseen -> -1)."""
    lookup = {c: i for i, c in enumerate(classes)}
    return np.array([lookup.get(v, -1) for v in labels]).reshape(-1, 1)


def model_predict(data, df, name):
    print(f"\n=== {name.upper()} ===")
    df = df.reset_index(drop=True)
    X = data.get_embeddings()

    # Stratify the folds on y2; drop the few tickets whose y2 class is too rare to split
    counts = df["y2"].value_counts()
    keep = df["y2"].map(counts).ge(N_SPLITS).to_numpy()
    df, X = df[keep].reset_index(drop=True), X[keep]

    preds = {col: np.empty(len(df), dtype=object) for col, _ in STAGES}
    base_preds = {col: np.empty(len(df), dtype=object) for col, _ in STAGES}
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=0)

    for train_idx, test_idx in skf.split(X, df["y2"]):
        X_tr, X_te = X[train_idx], X[test_idx]
        for col, _ in STAGES:
            y_tr = df[col].to_numpy()[train_idx]
            model = RandomForest(f"RandomForest_{col}", X_tr, y_tr)
            model.train(X_tr, y_tr)
            p = model.predict(X_te)
            preds[col][test_idx] = p

            dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
            base_preds[col][test_idx] = dummy.predict(X_te)

            # Add this stage's label as a feature for the next stage
            classes = sorted(set(y_tr))
            X_tr = np.hstack([X_tr, _encode(y_tr, classes)])
            X_te = np.hstack([X_te, _encode(p, classes)])

    rows = []
    for col, label in STAGES:
        y_true = df[col].to_numpy()
        rows.append({
            "Stage": f"{col} ({label})",
            "Accuracy": accuracy_score(y_true, preds[col]),
            "Macro F1": f1_score(y_true, preds[col], average="macro", zero_division=0),
            "Baseline accuracy": accuracy_score(y_true, base_preds[col]),
        })
        df[f"pred_{col}"] = preds[col]

    results = pd.DataFrame(rows)
    print(f"{N_SPLITS}-fold cross-validated results on {len(df)} tickets:")
    print(results.to_string(index=False, float_format="%.2f"))

    safe_name = name.strip().replace("&", "and").replace(" ", "_")
    df.to_csv(f"predictions_{safe_name}.csv", index=False)
    print(f"Saved: predictions_{safe_name}.csv")
    return results


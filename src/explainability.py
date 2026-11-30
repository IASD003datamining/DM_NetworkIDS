"""Model explainability and statistical model comparison.

* Permutation importance on the held-out test set (model-agnostic, computed
  on the *raw* input features, so one-hot columns are grouped back).
* Impurity-based importance of the Random Forest (aggregated per raw feature).
* Readable rules of a shallow Decision Tree (depth 3) for the report.
* Pairwise McNemar tests between the best models.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier, export_text

from src.constants import CATEGORICAL_COLUMNS, RANDOM_STATE
from src.statistics import holm_correction, mcnemar_test


def permutation_importance_table(model, X, y, scoring="f1_macro", n_repeats=5,
                                 max_rows=5000, seed=RANDOM_STATE) -> pd.DataFrame:
    X = X.reset_index(drop=True)
    y = np.asarray(y)
    if len(X) > max_rows:                      # stratification is not needed for importance
        idx = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
        X, y = X.iloc[idx], y[idx]
    r = permutation_importance(model, X, y, scoring=scoring, n_repeats=n_repeats,
                               random_state=seed, n_jobs=-1)
    return (pd.DataFrame({"feature": X.columns, "importance_mean": r.importances_mean,
                          "importance_std": r.importances_std})
            .sort_values("importance_mean", ascending=False).reset_index(drop=True))


def aggregated_tree_importance(pipeline) -> pd.DataFrame:
    """Impurity importance of a fitted tree pipeline, one-hot columns summed per raw feature."""
    pre, model = pipeline.named_steps["preprocess"], pipeline.named_steps["model"]
    names = pre.get_feature_names_out()
    imp = pd.Series(model.feature_importances_, index=names)
    raw = []
    for n in names:
        base = next((c for c in CATEGORICAL_COLUMNS if n.startswith(c + "_")), n)
        raw.append(base)
    return (imp.groupby(raw).sum().sort_values(ascending=False)
            .rename("importance").reset_index().rename(columns={"index": "feature"}))


def shallow_tree_rules(pipeline_factory, X, y, class_names, depth=3) -> str:
    """Fit an interpretable depth-limited tree with the same preprocessing; return its rules."""
    pipe = pipeline_factory()
    pipe.set_params(model=DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE))
    pipe.fit(X, y)
    names = list(pipe.named_steps["preprocess"].get_feature_names_out())
    return export_text(pipe.named_steps["model"], feature_names=names,
                       class_names=[str(c) for c in class_names])


def pairwise_mcnemar(predictions: pd.DataFrame, models) -> pd.DataFrame:
    rows = []
    for a, b in itertools.combinations(models, 2):
        r = mcnemar_test(predictions["y_true"], predictions[a], predictions[b])
        rows.append({"model_A": a, "model_B": b, **{k: v for k, v in r.items() if k not in ("test", "H0")}})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"], out["significant_holm"] = holm_correction(out["p_value"])
    return out

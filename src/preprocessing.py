"""Leakage-safe preprocessing pipeline for NSL-KDD.

All transformations are wrapped in a single scikit-learn ColumnTransformer so
that they are fitted on the training folds only (inside GridSearchCV) and
re-applied identically at inference time in the Streamlit app.

    numeric skewed  -> log1p -> StandardScaler (Z-score)
    numeric others  -> StandardScaler (Z-score)
    categorical     -> OneHotEncoder(handle_unknown="ignore")
    constant column -> dropped
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler,
                                   OneHotEncoder, StandardScaler)

from src.constants import (CATEGORICAL_COLUMNS, DROP_COLUMNS, FEATURE_COLUMNS,
                           LOG_COLUMNS)


def _log1p_clip(x):
    """log(1 + x) with negative values clipped to 0 (defensive for user input)."""
    return np.log1p(np.clip(x, 0, None))


def feature_groups():
    """Return (log_cols, plain_numeric_cols, categorical_cols, dropped_cols)."""
    numeric = [c for c in FEATURE_COLUMNS
               if c not in CATEGORICAL_COLUMNS and c not in DROP_COLUMNS]
    log_cols = [c for c in LOG_COLUMNS if c in numeric]
    plain = [c for c in numeric if c not in log_cols]
    return log_cols, plain, list(CATEGORICAL_COLUMNS), list(DROP_COLUMNS)


def build_preprocessor(scaler: str = "standard") -> ColumnTransformer:
    """Build the ColumnTransformer.

    scaler: "standard" (Z-score, default for KNN/SVM/NB/trees) or
            "minmax" (needed by MultinomialNB, which requires non-negative input).
    """
    if scaler not in ("standard", "minmax"):
        raise ValueError("scaler must be 'standard' or 'minmax'")
    make_scaler = StandardScaler if scaler == "standard" else MinMaxScaler
    log_cols, plain, cat, _ = feature_groups()

    log_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(_log1p_clip, feature_names_out="one-to-one")),
        ("scale", make_scaler()),
    ])
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", make_scaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[("log_num", log_pipe, log_cols),
                      ("num", num_pipe, plain),
                      ("cat", cat_pipe, cat)],
        remainder="drop",                      # drops num_outbound_cmds
        verbose_feature_names_out=False,
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Names of the columns produced by a *fitted* preprocessor."""
    return list(preprocessor.get_feature_names_out())

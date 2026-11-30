"""Reusable EDA computations shared by notebooks/02_eda.ipynb and the app.

Keeping the computations here (not inside the notebook or the app) removes
the code duplication of the previous version (notebook + desktop view).gggggggg
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.constants import CATEGORICAL_COLUMNS, CATEGORY_ORDER, DROP_COLUMNS, FEATURE_COLUMNS

NUMERIC = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]


def dataset_overview(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "features": len(FEATURE_COLUMNS),
        "numeric_features": len(NUMERIC),
        "categorical_features": len(CATEGORICAL_COLUMNS),
        "attack_types": int(df["label"].nunique() - 1),
        "attack_share": float(df["binary"].mean()),
        "missing_values": int(df[FEATURE_COLUMNS].isna().sum().sum()),
        "exact_duplicates": int(df.duplicated().sum()),
        "constant_features": [c for c in FEATURE_COLUMNS if df[c].nunique() <= 1],
    }


def descriptive_stats(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    cols = columns or NUMERIC
    d = df[cols].describe().T
    d["median"] = df[cols].median()
    d["skewness"] = df[cols].skew()
    d["kurtosis"] = df[cols].kurt()
    d["zero_pct"] = (df[cols] == 0).mean() * 100
    return d.round(4)


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    m = df[FEATURE_COLUMNS].isna().sum()
    return pd.DataFrame({"feature": m.index, "missing": m.values,
                         "missing_pct": (100 * m / len(df)).round(4).values})


def class_distribution(df: pd.DataFrame, target: str = "category") -> pd.DataFrame:
    counts = df[target].value_counts()
    if target == "category":
        counts = counts.reindex([c for c in CATEGORY_ORDER if c in counts.index])
    out = counts.rename("count").to_frame()
    out["percent"] = (100 * out["count"] / out["count"].sum()).round(3)
    out.index.name = target
    return out.reset_index()


def categorical_frequencies(df: pd.DataFrame, column: str, top: int = 15,
                            by: str | None = None) -> pd.DataFrame:
    if by is None:
        vc = df[column].value_counts().head(top)
        return vc.rename("count").rename_axis(column).reset_index()
    top_levels = df[column].value_counts().head(top).index
    sub = df[df[column].isin(top_levels)]
    return sub.groupby([column, by]).size().rename("count").reset_index()


def correlation_matrix(df: pd.DataFrame, method: str = "spearman", columns=None) -> pd.DataFrame:
    cols = [c for c in (columns or NUMERIC) if c not in DROP_COLUMNS and df[c].nunique() > 1]
    return df[cols].corr(method=method)


def class_profiles(df: pd.DataFrame, columns=None, target: str = "category") -> pd.DataFrame:
    """Median of key features per class (robust to the heavy skew)."""
    cols = columns or ["duration", "src_bytes", "dst_bytes", "count", "srv_count",
                       "serror_rate", "rerror_rate", "same_srv_rate", "dst_host_count"]
    return df.groupby(target)[cols].median().round(3)


def skewness_before_after_log(df: pd.DataFrame, columns) -> pd.DataFrame:
    return pd.DataFrame({
        "feature": columns,
        "skew_raw": [df[c].skew() for c in columns],
        "skew_log1p": [np.log1p(df[c].clip(lower=0)).skew() for c in columns],
    }).round(3)

"""Dataset validation and data-quality reporting for NSL-KDD.

Checks the course requirements (>= 10,000 raw records, >= 10 attributes),
schema, missing values, duplicates, constant columns, value ranges and
train/test overlap. Produces tidy tables saved under results/preprocessing/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.constants import (CATEGORICAL_COLUMNS, FEATURE_COLUMNS, MIN_ATTRIBUTES,
                           MIN_RAW_RECORDS)

RATE_COLUMNS = [c for c in FEATURE_COLUMNS if c.endswith("_rate")]


def check_requirements(df: pd.DataFrame) -> dict:
    """Verify the professor's minimum dataset size on the RAW data."""
    n_rows, n_attrs = len(df), len(FEATURE_COLUMNS)
    return {
        "raw_records": n_rows,
        "attributes": n_attrs,
        "min_records_required": MIN_RAW_RECORDS,
        "min_attributes_required": MIN_ATTRIBUTES,
        "records_ok": n_rows >= MIN_RAW_RECORDS,
        "attributes_ok": n_attrs >= MIN_ATTRIBUTES,
    }


def check_schema(df: pd.DataFrame) -> list[str]:
    """Return a list of schema problems (empty list = schema is valid)."""
    problems = []
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        problems.append(f"missing columns: {missing}")
    for col in FEATURE_COLUMNS:
        if col in df.columns and col not in CATEGORICAL_COLUMNS \
                and not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"column {col} should be numeric")
    for col in RATE_COLUMNS:
        if col in df.columns and ((df[col] < 0) | (df[col] > 1)).any():
            problems.append(f"column {col} has values outside [0, 1]")
    for col in ("src_bytes", "dst_bytes", "duration", "count", "srv_count"):
        if col in df.columns and (df[col] < 0).any():
            problems.append(f"column {col} has negative values")
    return problems


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """One row per feature: dtype, missing, unique values, constant flag, skewness."""
    rows = []
    for col in FEATURE_COLUMNS:
        s = df[col]
        numeric = pd.api.types.is_numeric_dtype(s)
        rows.append({
            "feature": col,
            "dtype": str(s.dtype),
            "type": "numeric" if numeric else "categorical",
            "missing": int(s.isna().sum()),
            "missing_pct": round(100 * s.isna().mean(), 4),
            "n_unique": int(s.nunique()),
            "is_constant": bool(s.nunique() <= 1),
            "zero_pct": round(100 * (s == 0).mean(), 2) if numeric else np.nan,
            "skewness": round(float(s.skew()), 3) if numeric else np.nan,
        })
    return pd.DataFrame(rows)


def duplicate_report(df: pd.DataFrame) -> dict:
    """Exact duplicates, and duplicates on features only (label conflicts)."""
    feat_dup = df.duplicated(subset=FEATURE_COLUMNS)
    conflicting = 0
    if feat_dup.any():
        grouped = df[df.duplicated(subset=FEATURE_COLUMNS, keep=False)] \
            .groupby(FEATURE_COLUMNS, dropna=False)["label"].nunique()
        conflicting = int((grouped > 1).sum())
    return {
        "exact_duplicates": int(df.duplicated().sum()),
        "feature_duplicates": int(feat_dup.sum()),
        "feature_duplicates_with_conflicting_labels": conflicting,
    }


def train_test_overlap(train: pd.DataFrame, test: pd.DataFrame) -> int:
    """Number of test records whose feature vector also appears in train."""
    keys_train = pd.util.hash_pandas_object(train[FEATURE_COLUMNS], index=False)
    keys_test = pd.util.hash_pandas_object(test[FEATURE_COLUMNS], index=False)
    return int(keys_test.isin(set(keys_train)).sum())


def unseen_labels(train: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    """Attack types present in the test set but never seen in training."""
    return sorted(set(test["label"]) - set(train["label"]))


def unseen_categories(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Categorical values (service, flag...) present in test only."""
    return {c: sorted(set(test[c]) - set(train[c])) for c in CATEGORICAL_COLUMNS}


def outlier_report(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    """IQR rule (1.5 x IQR) per numeric feature.

    Outliers are *reported*, not removed: in intrusion detection extreme
    values (huge src_bytes, many connections) are often the attack itself.
    """
    columns = columns or [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]
    rows = []
    for col in columns:
        s = df[col]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (s < lo) | (s > hi)
        attack_share = float(df.loc[mask, "binary"].mean()) if "binary" in df and mask.any() else np.nan
        rows.append({"feature": col, "q1": q1, "q3": q3, "iqr": iqr,
                     "lower": lo, "upper": hi, "n_outliers": int(mask.sum()),
                     "pct_outliers": round(100 * mask.mean(), 2),
                     "attack_share_among_outliers": round(attack_share, 4)
                     if not np.isnan(attack_share) else np.nan})
    return pd.DataFrame(rows).sort_values("pct_outliers", ascending=False)

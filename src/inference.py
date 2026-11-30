"""Inference helpers shared by the Streamlit app and the tests.

The app never retrains: it loads the exported pipelines (preprocessing +
classifier) from models/ and validates user input before predicting.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.constants import (BINARY_CLASS_NAMES, CATEGORICAL_COLUMNS,
                           FEATURE_COLUMNS, MODELS_DIR)

MODEL_FILES = {"binary": "nids_binary_pipeline.joblib",
               "category": "nids_category_pipeline.joblib"}
METADATA_FILE = "metadata.json"

# Valid ranges for user input (from KDDTrain+, rates are proportions).
RATE_COLUMNS = [c for c in FEATURE_COLUMNS if c.endswith("_rate")]
COUNT_LIMITS = {"count": 511, "srv_count": 511, "dst_host_count": 255, "dst_host_srv_count": 255}
BOOLEAN_COLUMNS = ["land", "logged_in", "root_shell", "is_host_login", "is_guest_login"]


class InputValidationError(ValueError):
    """Raised when a record cannot be scored safely."""


def model_path(task: str, models_dir: Path | None = None) -> Path:
    if task not in MODEL_FILES:
        raise ValueError(f"unknown task {task!r}")
    return Path(models_dir or MODELS_DIR) / MODEL_FILES[task]


@lru_cache(maxsize=4)
def load_pipeline(task: str = "binary", models_dir: str | None = None):
    path = model_path(task, Path(models_dir) if models_dir else None)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m src.export_model` first.")
    return joblib.load(path)


def load_metadata(models_dir: Path | None = None) -> dict:
    path = Path(models_dir or MODELS_DIR) / METADATA_FILE
    return json.loads(path.read_text()) if path.exists() else {}


def validate_records(df: pd.DataFrame, allowed_categories: dict | None = None) -> pd.DataFrame:
    """Check columns, types and ranges. Returns a clean copy with FEATURE_COLUMNS order.

    allowed_categories: {column: [values seen in training]}; unseen values are
    rejected so the user is told instead of silently getting an all-zero one-hot.
    """
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise InputValidationError(f"missing columns: {', '.join(missing)}")
    out = df[FEATURE_COLUMNS].copy()
    for c in CATEGORICAL_COLUMNS:
        out[c] = out[c].astype(str).str.strip()
    numeric = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]
    converted = out[numeric].apply(pd.to_numeric, errors="coerce")
    bad = converted.columns[converted.isna().any()].tolist()
    if bad:
        raise InputValidationError(f"non-numeric or empty values in: {', '.join(bad)}")
    out[numeric] = converted
    errors = []
    neg = [c for c in numeric if (out[c] < 0).any()]
    if neg:
        errors.append(f"negative values in: {', '.join(neg)}")
    rates = [c for c in RATE_COLUMNS if ((out[c] < 0) | (out[c] > 1)).any()]
    if rates:
        errors.append(f"rates must be in [0, 1]: {', '.join(rates)}")
    bools = [c for c in BOOLEAN_COLUMNS if (~out[c].isin([0, 1])).any()]
    if bools:
        errors.append(f"must be 0 or 1: {', '.join(bools)}")
    over = [c for c, m in COUNT_LIMITS.items() if (out[c] > m).any()]
    if over:
        errors.append("above protocol limit: " + ", ".join(f"{c}<={COUNT_LIMITS[c]}" for c in over))
    if allowed_categories:
        for c, allowed in allowed_categories.items():
            unknown = sorted(set(out[c]) - set(allowed))
            if unknown:
                errors.append(f"unknown {c}: {', '.join(unknown[:5])}")
    if errors:
        raise InputValidationError("; ".join(errors))
    return out


def predict(df: pd.DataFrame, task: str = "binary", pipeline=None,
            allowed_categories: dict | None = None, threshold: float | None = None) -> pd.DataFrame:
    """Validate then predict. Returns prediction, class probabilities and confidence.

    threshold (binary task only): alert when P(attack) >= threshold. Default None
    keeps the model's own decision (0.5). Lowering it trades more false alarms
    for fewer missed attacks; it is an operator choice, never tuned on KDDTest+.
    """
    pipe = pipeline or load_pipeline(task)
    X = validate_records(df, allowed_categories)
    classes = BINARY_CLASS_NAMES if task == "binary" else load_metadata().get(
        "category_classes", ["Normal", "DoS", "Probe", "R2L", "U2R"])
    y = pipe.predict(X)
    res = pd.DataFrame({"prediction": [classes[int(i)] for i in y]}, index=df.index)
    if hasattr(pipe, "predict_proba"):
        try:
            proba = pipe.predict_proba(X)
            for k, name in enumerate(classes):
                res[f"p_{name}"] = proba[:, k]
            res["confidence"] = proba.max(axis=1)
            if task == "binary" and threshold is not None:
                res["prediction"] = ["attack" if p >= threshold else "normal" for p in proba[:, 1]]
        except AttributeError:
            pass
    return res


def example_records() -> pd.DataFrame:
    """Two realistic records (taken from KDDTest+ patterns) for the demo form."""
    base = {c: 0 for c in FEATURE_COLUMNS}
    normal = {**base, "protocol_type": "tcp", "service": "http", "flag": "SF",
              "src_bytes": 232, "dst_bytes": 8153, "logged_in": 1, "count": 5, "srv_count": 5,
              "same_srv_rate": 1.0, "dst_host_count": 30, "dst_host_srv_count": 255,
              "dst_host_same_srv_rate": 1.0, "dst_host_same_src_port_rate": 0.03,
              "dst_host_srv_diff_host_rate": 0.04, "dst_host_serror_rate": 0.03,
              "dst_host_srv_serror_rate": 0.01, "dst_host_srv_rerror_rate": 0.01}
    syn_flood = {**base, "protocol_type": "tcp", "service": "private", "flag": "S0",
                 "count": 123, "srv_count": 6, "serror_rate": 1.0, "srv_serror_rate": 1.0,
                 "same_srv_rate": 0.05, "diff_srv_rate": 0.07, "dst_host_count": 255,
                 "dst_host_srv_count": 26, "dst_host_same_srv_rate": 0.10,
                 "dst_host_diff_srv_rate": 0.05, "dst_host_serror_rate": 1.0,
                 "dst_host_srv_serror_rate": 1.0}
    return pd.DataFrame([normal, syn_flood], index=["normal_http", "neptune_syn_flood"])[FEATURE_COLUMNS]


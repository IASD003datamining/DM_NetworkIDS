"""Select the final model per task and export it for the application.

Selection rule (decided BEFORE looking at the test set, to avoid selection bias):
    1. highest mean CV macro-F1 on KDDTrain+;
    2. among models within one CV standard deviation of the best, prefer the
       one that exposes predict_proba (needed for confidence in the app) and
       then the fastest inference.
KDDTest+ metrics are only *reported* in metadata.json, never used to choose.

Usage:  python -m src.export_model
"""
from __future__ import annotations

import datetime as dt
import json
import shutil

import pandas as pd
import sklearn

from src.constants import (CATEGORICAL_COLUMNS, CATEGORY_ORDER, FEATURE_COLUMNS,
                           MODELS_DIR, RESULTS_DIR, TRAIN_PATH)
from src.data_loader import load_nsl_kdd
from src.inference import METADATA_FILE, MODEL_FILES

PROBA_MODELS = {"random_forest", "decision_tree", "knn", "naive_bayes_gaussian",
                "naive_bayes_multinomial", "zero_r"}


def select_model(task: str) -> pd.Series:
    summ = pd.read_csv(RESULTS_DIR / task / "tuning_summary.csv")
    summ = summ[summ.model != "zero_r"]
    best = summ.loc[summ.cv_f1_macro_mean.idxmax()]
    close = summ[summ.cv_f1_macro_mean >= best.cv_f1_macro_mean - best.cv_f1_macro_std].copy()
    close["has_proba"] = close.model.isin(PROBA_MODELS)
    comp_path = RESULTS_DIR / task / "evaluation" / "model_comparison.csv"
    if comp_path.exists():
        speed = pd.read_csv(comp_path).set_index("model")["inference_ms_per_1k"]
        close["speed"] = close.model.map(speed)
    else:
        close["speed"] = 0.0
    close = close.sort_values(["has_proba", "cv_f1_macro_mean", "speed"],
                              ascending=[False, False, True])
    return close.iloc[0]


def export():
    MODELS_DIR.mkdir(exist_ok=True)
    train = load_nsl_kdd(TRAIN_PATH)
    num = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]
    meta = {
        "exported_at": dt.datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "feature_columns": FEATURE_COLUMNS,
        "category_classes": CATEGORY_ORDER,
        "binary_classes": ["normal", "attack"],
        "allowed_categories": {c: sorted(train[c].unique().tolist()) for c in CATEGORICAL_COLUMNS},
        "feature_medians": train[num].median().to_dict(),
        "feature_max": train[num].max().to_dict(),
        "selection_rule": "max CV macro-F1 (5-fold stratified); ties within 1 std -> predict_proba, then speed",
        "tasks": {},
    }
    for task, fname in MODEL_FILES.items():
        chosen = select_model(task)
        src = RESULTS_DIR / task / "fitted" / f"{chosen.model}.joblib"
        shutil.copy(src, MODELS_DIR / fname)
        info = {"model": chosen.model, "display_name": chosen.display_name,
                "best_params": json.loads(chosen.best_params),
                "cv_f1_macro_mean": float(chosen.cv_f1_macro_mean),
                "cv_f1_macro_std": float(chosen.cv_f1_macro_std), "file": fname}
        comp_path = RESULTS_DIR / task / "evaluation" / "model_comparison.csv"
        if comp_path.exists():
            row = pd.read_csv(comp_path).set_index("model").loc[chosen.model]
            info["test_metrics"] = {k: float(row[k]) for k in
                                    ("accuracy", "f1_macro", "recall_macro", "roc_auc", "fpr", "fnr")
                                    if k in row and pd.notna(row[k])}
        meta["tasks"][task] = info
        print(f"[{task}] exported {chosen.model} -> models/{fname}")
    (MODELS_DIR / METADATA_FILE).write_text(json.dumps(meta, indent=2, default=float))
    return meta


if __name__ == "__main__":
    export()

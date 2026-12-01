"""Hyper-parameter optimisation with Stratified K-Fold cross-validation.

Usage (from the project root):
    python -m src.train --task binary
    python -m src.train --task category --models decision_tree random_forest
    python -m src.train --task binary --quick          # small grids, smoke test
    python -m src.train --task binary --refit-only     # rebuild fitted/ from tuning_summary.csv

Protocol
--------
* Only KDDTrain+ is used here. KDDTest+ is never touched during tuning.
* GridSearchCV / RandomizedSearchCV, StratifiedKFold(K=5, shuffle, seed=42).
* Refit criterion: macro-F1 (accuracy is misleading with rare R2L/U2R classes).
* KNN and SVM (cost super-linear in n) are tuned on a stratified subsample
  of --tune-size rows (default 10,000); their best configuration is then refitted on the full
  training set.
Outputs (results/models/<task>/):
    tuning/cv_results_<model>.csv   full grid
    tuning_summary.csv              best params, CV mean +/- std, fit time
    fitted/<model>.joblib           best pipeline refitted on the full train set
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)

from src.constants import CV_FOLDS, RANDOM_STATE, RESULTS_DIR, TRAIN_PATH
from src.data_loader import load_nsl_kdd, split_xy
from src.models import get_model_specs

# Zero-R never predicts the minority class: precision is undefined there (expected).
warnings.filterwarnings("ignore", message=".*ill-defined.*")

SCORING = {"f1_macro": "f1_macro", "accuracy": "accuracy",
           "recall_macro": "recall_macro", "precision_macro": "precision_macro"}

QUICK_GRIDS = {
    "knn": {"model__n_neighbors": [3, 5]},
    "decision_tree": {"model__max_depth": [10, None]},
    "random_forest": {"model__n_estimators": [50], "model__max_depth": [None]},
    "naive_bayes_gaussian": {"model__var_smoothing": [1e-9, 1e-3]},
    "naive_bayes_multinomial": {"model__alpha": [0.1, 1.0]},
    "svm": {"model__kernel": ["rbf"], "model__C": [1, 10]},
}


def encode_target(y: pd.Series, task: str):
    """Integer-encode the target; returns (y_int, class_names)."""
    if task == "binary":
        return y.to_numpy(), ["normal", "attack"]
    from src.constants import CATEGORY_ORDER
    mapping = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    return y.map(mapping).to_numpy(), list(CATEGORY_ORDER)


def stratified_subsample(X, y, n, seed=RANDOM_STATE):
    if n is None or n >= len(X):
        return X, y
    X_sub, _, y_sub, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return X_sub, y_sub


def tune_model(spec, X, y, cv, quick=False, n_jobs=-1, verbose=0):
    grid = QUICK_GRIDS.get(spec.name, spec.param_grid) if quick else spec.param_grid
    pipe = spec.pipeline()
    if not grid:                                   # Zero-R: exempt from optimisation
        search = GridSearchCV(pipe, {}, cv=cv, scoring=SCORING, refit="f1_macro",
                              n_jobs=n_jobs, return_train_score=True)
    elif spec.search == "random":
        search = RandomizedSearchCV(pipe, grid, n_iter=spec.n_iter, cv=cv, scoring=SCORING,
                                    refit="f1_macro", n_jobs=n_jobs, random_state=RANDOM_STATE,
                                    return_train_score=True, verbose=verbose)
    else:
        search = GridSearchCV(pipe, grid, cv=cv, scoring=SCORING, refit="f1_macro",
                              n_jobs=n_jobs, return_train_score=True, verbose=verbose)
    t0 = time.perf_counter()
    search.fit(X, y)
    return search, time.perf_counter() - t0


def run(task="binary", model_names=None, tune_size=10000, quick=False, out_dir=None,
        n_jobs=-1, verbose=0):
    out_dir = Path(out_dir or RESULTS_DIR / task)
    (out_dir / "tuning").mkdir(parents=True, exist_ok=True)
    (out_dir / "fitted").mkdir(parents=True, exist_ok=True)

    df = load_nsl_kdd(TRAIN_PATH)
    X, y_raw = split_xy(df, task)
    y, class_names = encode_target(y_raw, task)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    specs = get_model_specs()
    model_names = model_names or list(specs)

    rows = []
    for name in model_names:
        spec = specs[name]
        X_t, y_t = stratified_subsample(X, y, tune_size) if spec.tune_on_subsample else (X, y)
        print(f"[{task}] tuning {name} on {len(X_t):,} rows ...", flush=True)
        search, tune_time = tune_model(spec, X_t, y_t, cv, quick=quick, n_jobs=n_jobs,
                                       verbose=verbose)
        cvres = pd.DataFrame(search.cv_results_)
        keep = [c for c in cvres.columns if c.startswith(("param_", "mean_", "std_", "rank_"))]
        cvres[keep].to_csv(out_dir / "tuning" / f"cv_results_{name}.csv", index=False)

        best = search.best_estimator_
        if spec.tune_on_subsample and len(X_t) < len(X):
            t0 = time.perf_counter()
            best = spec.pipeline().set_params(**search.best_params_).fit(X, y)
            refit_time = time.perf_counter() - t0
        else:
            refit_time = float(search.refit_time_)
        joblib.dump(best, out_dir / "fitted" / f"{name}.joblib", compress=3)

        i = search.best_index_
        rows.append({
            "model": name, "display_name": spec.display_name,
            "n_tuning_rows": len(X_t), "n_candidates": len(cvres),
            "cv_f1_macro_mean": cvres.loc[i, "mean_test_f1_macro"],
            "cv_f1_macro_std": cvres.loc[i, "std_test_f1_macro"],
            "cv_accuracy_mean": cvres.loc[i, "mean_test_accuracy"],
            "cv_recall_macro_mean": cvres.loc[i, "mean_test_recall_macro"],
            "cv_precision_macro_mean": cvres.loc[i, "mean_test_precision_macro"],
            "train_f1_macro_mean": cvres.loc[i, "mean_train_f1_macro"],
            "mean_fit_time_s": cvres.loc[i, "mean_fit_time"],
            "tuning_time_s": round(tune_time, 1), "final_refit_time_s": round(refit_time, 2),
            "best_params": json.dumps({k.replace("model__", ""): (v if not isinstance(v, np.generic) else v.item())
                                       for k, v in search.best_params_.items()}, default=str),
        })
        print(f"    best macro-F1 = {rows[-1]['cv_f1_macro_mean']:.4f} "
              f"+/- {rows[-1]['cv_f1_macro_std']:.4f}  {rows[-1]['best_params']}", flush=True)

    summary = pd.DataFrame(rows)
    path = out_dir / "tuning_summary.csv"
    if path.exists() and model_names != list(specs):     # partial run: merge
        old = pd.read_csv(path)
        summary = pd.concat([old[~old.model.isin(summary.model)], summary], ignore_index=True)
    summary.to_csv(path, index=False)
    (out_dir / "classes.json").write_text(json.dumps(class_names))
    return summary


def refit_from_summary(task="binary", out_dir=None):
    """Rebuild results/models/<task>/fitted/*.joblib from the committed tuning_summary.csv.

    The fitted models are not versioned (size); any team member can regenerate
    them in a few minutes with the *already selected* hyper-parameters, without
    re-running the grid search.
    """
    out_dir = Path(out_dir or RESULTS_DIR / task)
    (out_dir / "fitted").mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(out_dir / "tuning_summary.csv")
    X, y_raw = split_xy(load_nsl_kdd(TRAIN_PATH), task)
    y, _ = encode_target(y_raw, task)
    specs = get_model_specs()
    for r in summary.itertuples():
        params = {f"model__{k}": v for k, v in json.loads(r.best_params).items()}
        pipe = specs[r.model].pipeline().set_params(**params)
        t0 = time.perf_counter()
        pipe.fit(X, y)
        joblib.dump(pipe, out_dir / "fitted" / f"{r.model}.joblib", compress=3)
        print(f"[{task}] refitted {r.model} in {time.perf_counter() - t0:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["binary", "category"], default="binary")
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--tune-size", type=int, default=10000)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--refit-only", action="store_true",
                   help="skip the search; refit the best params stored in tuning_summary.csv")
    a = p.parse_args()
    if a.refit_only:
        refit_from_summary(a.task)
        return
    print(run(a.task, a.models, a.tune_size, a.quick, n_jobs=a.n_jobs).to_string())


if __name__ == "__main__":
    main()

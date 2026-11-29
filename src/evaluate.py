"""Evaluation of the tuned models on the official, held-out KDDTest+ set.

Usage:
    python -m src.evaluate --task binary
    python -m src.evaluate --task category

KDDTest+ contains 17 attack types that never appear in KDDTrain+, so this is
an honest estimate of generalisation to *novel* attacks, not an i.i.d. split.

Outputs (results/models/<task>/evaluation/):
    model_comparison.csv            multi-criteria comparison table
    per_class_<model>.csv           classification report per class
    confusion_<model>.png           row-normalised confusion matrices
    confusion_matrices_all.png      grid of all confusion matrices
    roc_curves.png / pr_curves.png  ROC and Precision-Recall curves
    predictions.csv                 test predictions of every model (for McNemar)
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, auc, average_precision_score,
                             balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore", message=".*ill-defined.*")


def _scores(model, X):
    """Probability if available, otherwise decision_function, otherwise None."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except AttributeError:
            pass
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def fpr_fnr(y_true, y_pred, n_classes):
    """Macro-averaged false positive and false negative rates (one-vs-rest)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    fprs, fnrs = [], []
    for i in range(n_classes):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        if (tp + fn) > 0:
            fnrs.append(fn / (tp + fn))
        if (fp + tn) > 0:
            fprs.append(fp / (fp + tn))
    return float(np.mean(fprs)), float(np.mean(fnrs))


def compute_metrics(model, X, y_true, n_classes):
    """Return (metrics dict, y_pred, scores). y_true holds integer-encoded labels."""
    t0 = time.perf_counter()
    y_pred = model.predict(X)
    inference_s = time.perf_counter() - t0
    kw = dict(zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", **kw),
        "recall_macro": recall_score(y_true, y_pred, average="macro", **kw),
        "f1_macro": f1_score(y_true, y_pred, average="macro", **kw),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", **kw),
        "inference_ms_per_1k": 1000 * inference_s / len(y_true) * 1000,
    }
    if n_classes == 2:
        out["precision_attack"] = precision_score(y_true, y_pred, **kw)
        out["recall_attack"] = recall_score(y_true, y_pred, **kw)          # detection rate
        out["f1_attack"] = f1_score(y_true, y_pred, **kw)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out["fpr"] = fp / (fp + tn) if (fp + tn) else np.nan               # false alarms
        out["fnr"] = fn / (fn + tp) if (fn + tp) else np.nan               # missed attacks
    else:
        out["fpr"], out["fnr"] = fpr_fnr(y_true, y_pred, n_classes)
        rec = recall_score(y_true, y_pred, average=None, labels=range(n_classes), **kw)
        out["recall_R2L"], out["recall_U2R"] = rec[3], rec[4]
    out["roc_auc"] = out["pr_auc"] = np.nan
    s = _scores(model, X)
    if s is not None:
        try:
            if n_classes == 2:
                s1 = s[:, 1] if s.ndim == 2 else s
                out["roc_auc"] = roc_auc_score(y_true, s1)
                out["pr_auc"] = average_precision_score(y_true, s1)
            else:
                # one-vs-rest macro AUC computed per class: valid for probabilities AND for
                # SVM decision scores (sklearn's multi_class="ovr" requires probabilities)
                yb = label_binarize(y_true, classes=range(n_classes))
                present = [k for k in range(n_classes) if 0 < yb[:, k].sum() < len(yb)]
                out["roc_auc"] = float(np.mean([roc_auc_score(yb[:, k], s[:, k]) for k in present]))
                out["pr_auc"] = float(np.mean([average_precision_score(yb[:, k], s[:, k]) for k in present]))
        except ValueError:
            pass
    return out, y_pred, s


def plot_confusion_matrix(y_true, y_pred, class_names, title, path=None, ax=None):
    """Row-normalised confusion matrix (recall per class) annotated with counts."""
    labels = range(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    annot = np.array([[f"{norm[i, j]:.2f}\n({cm[i, j]})" for j in labels] for i in labels])
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(1.6 * len(class_names) + 2,) * 2)
    sns.heatmap(norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=own,
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    if own and path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return cm


def plot_roc_pr(curves, n_classes, out_dir):
    """curves: {display_name: (y_true, scores)}. Binary: attack class; multiclass: macro OvR."""
    fig_roc, ax_roc = plt.subplots(figsize=(7, 6))
    fig_pr, ax_pr = plt.subplots(figsize=(7, 6))
    for name, (y, s) in curves.items():
        if s is None:
            continue
        if n_classes == 2:
            s1 = s[:, 1] if s.ndim == 2 else s
            fpr, tpr, _ = roc_curve(y, s1)
            prec, rec, _ = precision_recall_curve(y, s1)
            ax_roc.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
            ax_pr.plot(rec, prec, label=f"{name} (AP={average_precision_score(y, s1):.3f})")
        else:
            yb = label_binarize(y, classes=range(n_classes))
            grid = np.linspace(0, 1, 201)
            tprs = []
            for k in range(n_classes):
                if yb[:, k].sum() == 0:
                    continue
                fpr, tpr, _ = roc_curve(yb[:, k], s[:, k])
                tprs.append(np.interp(grid, fpr, tpr))
            mean_tpr = np.mean(tprs, axis=0)
            ax_roc.plot(grid, mean_tpr, label=f"{name} (macro AUC={auc(grid, mean_tpr):.3f})")
            prec, rec, _ = precision_recall_curve(yb.ravel(), s.ravel())
            ax_pr.plot(rec, prec, label=f"{name} (micro AP={average_precision_score(yb, s, average='micro'):.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves - KDDTest+")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves - KDDTest+")
    for ax in (ax_roc, ax_pr):
        ax.legend(fontsize=8, loc="lower right" if ax is ax_roc else "lower left")
        ax.grid(alpha=.3)
    fig_roc.savefig(out_dir / "roc_curves.png", dpi=200, bbox_inches="tight")
    fig_pr.savefig(out_dir / "pr_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig_roc)
    plt.close(fig_pr)


def evaluate_task(task="binary", results_dir=None):
    from src.constants import RESULTS_DIR, TEST_PATH
    from src.data_loader import load_nsl_kdd, split_xy
    from src.train import encode_target

    base = Path(results_dir or RESULTS_DIR / task)
    out_dir = base / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(base / "tuning_summary.csv")
    df_test = load_nsl_kdd(TEST_PATH)
    X_test, y_raw = split_xy(df_test, task)
    y_test, class_names = encode_target(y_raw, task)
    n_classes = len(class_names)

    rows, curves, preds = [], {}, {"y_true": y_test, "label": df_test["label"].to_numpy()}
    n_models = len(summary)
    ncols = min(4, n_models)
    fig, axes = plt.subplots(int(np.ceil(n_models / ncols)), ncols,
                             figsize=(4.2 * ncols, 4 * np.ceil(n_models / ncols)))
    axes = np.atleast_1d(axes).ravel()
    for ax_i, r in enumerate(summary.itertuples()):
        model = joblib.load(base / "fitted" / f"{r.model}.joblib")
        metrics, y_pred, scores = compute_metrics(model, X_test, y_test, n_classes)
        rows.append({"model": r.model, "display_name": r.display_name,
                     "cv_f1_macro": r.cv_f1_macro_mean, "cv_f1_macro_std": r.cv_f1_macro_std,
                     "fit_time_s": r.final_refit_time_s, **metrics})
        curves[r.display_name] = (y_test, scores)
        preds[r.model] = y_pred
        rep = classification_report(y_test, y_pred, labels=range(n_classes),
                                    target_names=class_names, output_dict=True, zero_division=0)
        pd.DataFrame(rep).T.to_csv(out_dir / f"per_class_{r.model}.csv")
        plot_confusion_matrix(y_test, y_pred, class_names, r.display_name,
                              out_dir / f"confusion_{r.model}.png")
        plot_confusion_matrix(y_test, y_pred, class_names, r.display_name, ax=axes[ax_i])
    for ax in axes[n_models:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices_all.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    plot_roc_pr(curves, n_classes, out_dir)
    comparison = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    comparison["generalisation_gap"] = comparison["cv_f1_macro"] - comparison["f1_macro"]
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)
    pd.DataFrame(preds).to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "classes.json").write_text(json.dumps(class_names))
    return comparison


def detection_by_attack_type(predictions: pd.DataFrame, model: str, seen_labels) -> pd.DataFrame:
    """Binary task: detection rate per attack type, flagged seen/unseen in training."""
    att = predictions[predictions["label"] != "normal"]
    g = att.groupby("label").apply(lambda d: pd.Series({
        "n": len(d), "detected": int((d[model] == 1).sum())}), include_groups=False)
    g["detection_rate"] = g["detected"] / g["n"]
    g["seen_in_training"] = g.index.isin(seen_labels)
    return g.sort_values("n", ascending=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["binary", "category"], default="binary")
    a = p.parse_args()
    cols = ["display_name", "cv_f1_macro", "accuracy", "f1_macro", "recall_macro", "roc_auc", "fpr", "fnr"]
    print(evaluate_task(a.task)[cols].to_string(index=False))


if __name__ == "__main__":
    main()

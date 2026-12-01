import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from src.data_loader import split_xy
from src.evaluate import compute_metrics, detection_by_attack_type, fpr_fnr, plot_confusion_matrix
from src.explainability import aggregated_tree_importance, pairwise_mcnemar, permutation_importance_table
from src.models import get_model_specs
from src.train import encode_target


def _fit(df, task, name="random_forest"):
    X, y_raw = split_xy(df, task)
    y, classes = encode_target(y_raw, task)
    pipe = get_model_specs()[name].pipeline()
    if name == "random_forest":
        pipe.set_params(model__n_estimators=20)
    return pipe.fit(X, y), X, y, classes


def test_binary_metrics(synthetic_df):
    model, X, y, _ = _fit(synthetic_df, "binary")
    m, y_pred, s = compute_metrics(model, X, y, 2)
    for k in ("accuracy", "f1_macro", "recall_attack", "fpr", "fnr", "roc_auc", "inference_ms_per_1k"):
        assert k in m
    assert 0 <= m["fpr"] <= 1 and m["roc_auc"] > 0.9


def test_multiclass_metrics_include_minority_recall(synthetic_df):
    model, X, y, classes = _fit(synthetic_df, "category")
    m, _, _ = compute_metrics(model, X, y, len(classes))
    assert "recall_U2R" in m and "recall_R2L" in m


def test_fpr_fnr_perfect():
    y = np.array([0, 1, 2, 2])
    assert fpr_fnr(y, y, 3) == (0.0, 0.0)


def test_confusion_counts(tmp_path):
    cm = plot_confusion_matrix([0, 1, 1], [0, 1, 0], ["n", "a"], "t", tmp_path / "cm.png")
    assert cm.tolist() == [[1, 0], [1, 1]] and (tmp_path / "cm.png").exists()


def test_svm_without_proba_gets_auc(synthetic_df):
    model, X, y, _ = _fit(synthetic_df, "binary", "svm")
    m, _, s = compute_metrics(model, X, y, 2)
    assert s is not None and not np.isnan(m["roc_auc"])


def test_importances(synthetic_df):
    model, X, y, _ = _fit(synthetic_df, "binary")
    agg = aggregated_tree_importance(model)
    assert "service" in set(agg.feature) and abs(agg.importance.sum() - 1) < 1e-6
    perm = permutation_importance_table(model, X, y, n_repeats=2, max_rows=200)
    assert len(perm) == X.shape[1]


def test_detection_by_type_and_mcnemar():
    preds = pd.DataFrame({"y_true": [1, 1, 1, 0], "label": ["a", "a", "b", "normal"],
                          "m1": [1, 0, 1, 0], "m2": [1, 1, 1, 0]})
    d = detection_by_attack_type(preds, "m1", seen_labels=["a"])
    assert d.loc["a", "detection_rate"] == 0.5 and not d.loc["b", "seen_in_training"]
    mc = pairwise_mcnemar(preds, ["m1", "m2"])
    assert len(mc) == 1 and "p_holm" in mc


def test_multiclass_svm_scores_get_auc(synthetic_df):
    model, X, y, classes = _fit(synthetic_df, "category", "svm")
    m, _, _ = compute_metrics(model, X, y, len(classes))
    assert not np.isnan(m["roc_auc"]) and 0.5 <= m["roc_auc"] <= 1

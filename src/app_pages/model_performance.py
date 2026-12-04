"""Model comparison page: CV tuning results + held-out KDDTest+ metrics."""
import json

import plotly.express as px
import streamlit as st

from src.app_pages.common import read_csv, results_path

METRICS = ["accuracy", "balanced_accuracy", "f1_macro", "recall_macro", "precision_macro",
           "f1_weighted", "roc_auc", "fpr", "fnr", "inference_ms_per_1k"]


def render():
    st.title("🏆 Model performance")
    task = st.radio("Task", ["binary", "category"], horizontal=True,
                    format_func=lambda t: "Binary (normal / attack)" if t == "binary"
                    else "Multiclass (Normal, DoS, Probe, R2L, U2R)")
    comp = read_csv(str(results_path(task, "evaluation", "model_comparison.csv")))
    tuning = read_csv(str(results_path(task, "tuning_summary.csv")))
    if comp is None or tuning is None:
        st.warning("Results not found - run `python -m src.train` and `python -m src.evaluate`.")
        return

    st.subheader("Multi-criteria comparison on KDDTest+")
    shown = ["display_name", "cv_f1_macro"] + [m for m in METRICS if m in comp] + ["fit_time_s"]
    st.dataframe(comp[shown].style.format(precision=4)
                 .highlight_max(subset=["f1_macro", "recall_macro", "accuracy"], color="#d4edda"),
                 use_container_width=True, hide_index=True)

    metric = st.selectbox("Metric to plot", [m for m in METRICS if m in comp], index=2)
    st.plotly_chart(px.bar(comp.sort_values(metric), x=metric, y="display_name", orientation="h",
                           text_auto=".3f"), use_container_width=True)

    c1, c2 = st.columns(2)
    long = comp.melt(id_vars="display_name", value_vars=["cv_f1_macro", "f1_macro"],
                     var_name="set", value_name="macro-F1")
    long["set"] = long["set"].map({"cv_f1_macro": "5-fold CV (KDDTrain+)", "f1_macro": "KDDTest+"})
    c1.plotly_chart(px.bar(long, x="display_name", y="macro-F1", color="set", barmode="group",
                           title="Cross-validation vs held-out test"), use_container_width=True)
    c1.caption("The gap is expected: KDDTest+ contains 17 attack types absent from training.")
    roc = results_path(task, "evaluation", "roc_curves.png")
    if roc.exists():
        c2.image(str(roc), caption="ROC curves on KDDTest+")

    st.subheader("Confusion matrices")
    model = st.selectbox("Model", comp["model"], format_func=lambda m: comp.set_index("model").loc[m, "display_name"])
    c1, c2 = st.columns([1, 1])
    cm = results_path(task, "evaluation", f"confusion_{model}.png")
    if cm.exists():
        c1.image(str(cm))
    per_class = read_csv(str(results_path(task, "evaluation", f"per_class_{model}.csv")))
    if per_class is not None:
        c2.dataframe(per_class.rename(columns={"Unnamed: 0": "class"}).round(4), hide_index=True)

    st.subheader("Hyper-parameter optimisation (GridSearchCV, stratified 5-fold)")
    t = tuning.copy()
    t["best_params"] = t["best_params"].apply(lambda s: ", ".join(f"{k}={v}" for k, v in json.loads(s).items()))
    st.dataframe(t[["display_name", "n_tuning_rows", "n_candidates", "cv_f1_macro_mean", "cv_f1_macro_std",
                    "train_f1_macro_mean", "tuning_time_s", "best_params"]].round(4),
                 use_container_width=True, hide_index=True)

    st.subheader("Explainability")
    imp = read_csv(str(results_path(task, "evaluation", "permutation_importance.csv")))
    if imp is not None:
        st.plotly_chart(px.bar(imp.head(15).iloc[::-1], x="importance_mean", y="feature", orientation="h",
                               error_x="importance_std",
                               title="Permutation importance of the deployed model (drop in macro-F1)"),
                        use_container_width=True)
    mc = read_csv(str(results_path(task, "evaluation", "mcnemar_tests.csv")))
    if mc is not None:
        st.markdown("**McNemar tests** - do the best models make significantly different errors?")
        st.dataframe(mc.round(5), hide_index=True, use_container_width=True)

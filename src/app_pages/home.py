"""Overview page : problem, dataset, pipeline and headline results."""
import streamlit as st

from src.app_pages.common import get_data, get_metadata
from src.eda import dataset_overview


def render():
    st.title("🛡️ Network Intrusion Detection System")
    st.markdown(
        "Classical machine-learning NIDS trained on **NSL-KDD** (Tavallaee et al., 2009). "
        "Each record summarises one TCP/UDP/ICMP connection with 41 features; the goal is to "
        "decide whether it is **normal** or an **attack**, and which family of attack "
        "(**DoS, Probe, R2L, U2R**).")

    train, test = get_data("train"), get_data("test")
    ov = dataset_overview(train)
    c = st.columns(5)
    c[0].metric("Training records", f"{ov['rows']:,}")
    c[1].metric("Test records (KDDTest+)", f"{len(test):,}")
    c[2].metric("Features", ov["features"], f"{ov['categorical_features']} categorical")
    c[3].metric("Attack types (train)", ov["attack_types"])
    c[4].metric("Attack share (train)", f"{100 * ov['attack_share']:.1f}%")

    unseen = sorted(set(test.label) - set(train.label))
    st.info(f"KDDTest+ contains **{len(unseen)} attack types never seen in training** "
            f"({test.label.isin(unseen).sum():,} records): the test score measures "
            "generalisation to novel attacks.")

    st.subheader("Pipeline")
    st.graphviz_chart("""
    digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontsize=10];
      raw [label="Raw NSL-KDD\\n125,973 + 22,544"]; val [label="Validation\\nschema, duplicates"];
      eda [label="EDA +\\nstatistical tests"]; pre [label="log1p + Z-score\\none-hot"];
      cv [label="GridSearchCV\\nStratified 5-fold"]; ev [label="KDDTest+\\nevaluation"];
      app [label="Streamlit app"];
      raw -> val -> eda -> pre -> cv -> ev -> app; }""")

    meta = get_metadata()
    if meta.get("tasks"):
        st.subheader("Deployed models")
        cols = st.columns(len(meta["tasks"]))
        for col, (task, info) in zip(cols, meta["tasks"].items()):
            with col:
                st.markdown(f"**{task.capitalize()} task** - {info['display_name']}")
                tm = info.get("test_metrics", {})
                st.metric("CV macro-F1", f"{info['cv_f1_macro_mean']:.4f}")
                if tm:
                    st.metric("Test macro-F1 (KDDTest+)", f"{tm['f1_macro']:.4f}")
                    st.metric("Test accuracy", f"{tm['accuracy']:.4f}")
    else:
        st.warning("No exported model found - run `python -m src.export_model`.")

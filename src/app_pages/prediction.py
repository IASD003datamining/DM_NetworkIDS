"""Real-time prediction (rubric 2.3): dynamic form + batch CSV scoring.

The form only exposes the features that matter most (by permutation
importance); every other feature is pre-filled with its training median and
can be edited in the "advanced" section.
"""
import io

import pandas as pd
import plotly.express as px
import streamlit as st

from src.app_pages.common import get_metadata, get_model
from src.constants import CATEGORICAL_COLUMNS, FEATURE_COLUMNS
from src.inference import (BOOLEAN_COLUMNS, RATE_COLUMNS, InputValidationError,
                           example_records, predict)

KEY_FEATURES = ["protocol_type", "service", "flag", "src_bytes", "dst_bytes", "duration",
                "logged_in", "count", "srv_count", "serror_rate", "rerror_rate", "same_srv_rate",
                "diff_srv_rate", "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
                "dst_host_serror_rate", "dst_host_same_src_port_rate"]


def _input_widget(col, feature, default, meta, key):
    allowed = meta.get("allowed_categories", {})
    if feature in CATEGORICAL_COLUMNS:
        options = allowed.get(feature, [default])
        return col.selectbox(feature, options, index=options.index(default) if default in options else 0, key=key)
    if feature in BOOLEAN_COLUMNS:
        return col.selectbox(feature, [0, 1], index=int(default), key=key)
    if feature in RATE_COLUMNS:
        return col.slider(feature, 0.0, 1.0, float(default), 0.01, key=key)
    return col.number_input(feature, min_value=0, value=int(default), step=1, key=key)


def _threshold():
    return st.sidebar.slider(
        "Alert threshold P(attack)", 0.05, 0.95, 0.50, 0.05,
        help="Lower = fewer missed attacks but more false alarms. On KDDTest+ the deployed "
             "forest ranks attacks well (ROC-AUC 0.96) but misses many novel attacks at 0.5.")


def _single(meta, threshold):
    examples = example_records()
    preset = st.selectbox("Start from", ["training medians", *examples.index])
    base = (examples.loc[preset].to_dict() if preset != "training medians" else
            {**meta.get("feature_medians", {}), "protocol_type": "tcp", "service": "http", "flag": "SF"})
    with st.form("single"):
        values = {}
        cols = st.columns(3)
        for i, f in enumerate(KEY_FEATURES):
            values[f] = _input_widget(cols[i % 3], f, base.get(f, 0), meta, f"{preset}_{f}")
        with st.expander("Advanced: the other 23 features"):
            cols = st.columns(3)
            for i, f in enumerate([f for f in FEATURE_COLUMNS if f not in KEY_FEATURES]):
                values[f] = _input_widget(cols[i % 3], f, base.get(f, 0), meta, f"{preset}_{f}")
        submitted = st.form_submit_button("🔎 Analyse connection", type="primary")
    if not submitted:
        return
    record = pd.DataFrame([values])[FEATURE_COLUMNS]
    allowed = meta.get("allowed_categories")
    try:
        res_b = predict(record, "binary", get_model("binary"), allowed, threshold).iloc[0]
        res_c = predict(record, "category", get_model("category"), allowed).iloc[0]
    except InputValidationError as exc:
        st.error(f"Invalid input: {exc}")
        return
    attack = res_b["prediction"] == "attack"
    (st.error if attack else st.success)(
        f"**{'🚨 ATTACK' if attack else '✅ NORMAL'}** - "
        f"P(attack) = {res_b.get('p_attack', float('nan')):.1%} (threshold {threshold:.2f})  ·  "
        f"multiclass model: **{res_c['prediction']}**")
    probs = {k[2:]: v for k, v in res_c.items() if k.startswith("p_")}
    if probs:
        st.plotly_chart(px.bar(x=list(probs), y=list(probs.values()), labels={"x": "class", "y": "probability"},
                               range_y=[0, 1], title="Multiclass probabilities"), use_container_width=True)
    if attack and res_c["prediction"] == "Normal":
        st.warning("The two models disagree: treat this connection as suspicious and inspect it.")


def _batch(meta, threshold):
    st.markdown("Upload a CSV with the 41 NSL-KDD feature columns (header required). "
                "Raw NSL-KDD files without header are also accepted.")
    template = example_records().reset_index(drop=True)
    st.download_button("Download a template CSV", template.to_csv(index=False), "template.csv", "text/csv")
    up = st.file_uploader("CSV file", type=["csv", "txt"])
    if up is None:
        return
    raw = up.getvalue()
    df = pd.read_csv(io.BytesIO(raw))
    if not set(FEATURE_COLUMNS).issubset(df.columns):          # headerless raw NSL-KDD file
        df = pd.read_csv(io.BytesIO(raw), header=None)
        df = df.iloc[:, :len(FEATURE_COLUMNS)]
        df.columns = FEATURE_COLUMNS
    if len(df) > 200_000:
        st.error("File too large (max 200,000 rows).")
        return
    try:
        rb = predict(df, "binary", get_model("binary"), meta.get("allowed_categories"), threshold)
        rc = predict(df, "category", get_model("category"), meta.get("allowed_categories"))
    except InputValidationError as exc:
        st.error(f"Invalid file: {exc}")
        return
    out = df.copy()
    out["prediction_binary"] = rb["prediction"].values
    out["attack_probability"] = rb.get("p_attack", pd.Series(index=rb.index, dtype=float)).values
    out["prediction_category"] = rc["prediction"].values
    c = st.columns(3)
    c[0].metric("Records", f"{len(out):,}")
    c[1].metric("Flagged as attack", f"{(out.prediction_binary == 'attack').sum():,}")
    c[2].metric("Attack rate", f"{(out.prediction_binary == 'attack').mean():.1%}")
    st.plotly_chart(px.histogram(out, x="prediction_category", color="prediction_category"),
                    use_container_width=True)
    st.dataframe(out.head(500), use_container_width=True)
    st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv", "text/csv")


def render():
    st.title("🔎 Real-time intrusion prediction")
    meta = get_metadata()
    if not meta.get("tasks"):
        st.error("No exported model - run `python -m src.export_model`.")
        return
    b, c = meta["tasks"]["binary"], meta["tasks"]["category"]
    st.caption(f"Binary model: **{b['display_name']}** · Multiclass model: **{c['display_name']}** "
               "(loaded from models/, no retraining in the app)")
    threshold = _threshold()
    t1, t2 = st.tabs(["Single connection", "Batch CSV"])
    with t1:
        _single(meta, threshold)
    with t2:
        _batch(meta, threshold)

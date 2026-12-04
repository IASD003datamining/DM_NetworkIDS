"""Interactive EDA dashboard (rubric 2.2).

Elements: (1) descriptive statistics, (2) missing data, (3) numeric
distributions, (4) categorical frequencies, (5) correlation matrix,
(6) interactive filters (sidebar) + class distribution, box plots and a
bivariate scatter. Every element reacts to the sidebar filters.
"""
import numpy as np
import plotly.express as px
import streamlit as st

from src.app_pages.common import get_data, sidebar_filters
from src.constants import CATEGORICAL_COLUMNS, CATEGORY_ORDER
from src.eda import (NUMERIC, categorical_frequencies, class_distribution,
                     correlation_matrix, descriptive_stats, missing_table)

COLORS = {"Normal": "#4C72B0", "DoS": "#DD8452", "Probe": "#55A868", "R2L": "#C44E52", "U2R": "#8172B3"}


def render():
    st.title("📊 Interactive EDA dashboard")
    split = st.sidebar.selectbox("Dataset", ["train", "test"],
                                 format_func=lambda s: "KDDTrain+" if s == "train" else "KDDTest+")
    df = sidebar_filters(get_data(split), key="eda")
    if df.empty:
        st.warning("No record matches the filters.")
        return
    log_scale = st.sidebar.toggle("log1p transform for numeric plots", value=True)

    tabs = st.tabs(["Class distribution", "Descriptive stats", "Missing data",
                    "Numeric distributions", "Categorical frequencies", "Correlations", "Bivariate"])

    with tabs[0]:
        target = st.radio("Target", ["category", "label", "binary"], horizontal=True)
        dist = class_distribution(df, target)
        fig = px.bar(dist, x=target, y="count", text="percent", log_y=st.checkbox("log y-axis", True),
                     color=target if target == "category" else None, color_discrete_map=COLORS)
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("The training set is highly imbalanced: U2R represents 0.04 % of records, "
                   "which is why models are compared with macro-F1 rather than accuracy.")

    with tabs[1]:
        cols = st.multiselect("Features", NUMERIC, default=["duration", "src_bytes", "dst_bytes",
                                                             "count", "srv_count", "serror_rate"])
        if cols:
            st.dataframe(descriptive_stats(df, cols), use_container_width=True)
        by = st.checkbox("Median per category")
        if by and cols:
            st.dataframe(df.groupby("category")[cols].median().reindex(CATEGORY_ORDER).dropna(how="all"))

    with tabs[2]:
        m = missing_table(df)
        st.metric("Total missing values", int(m["missing"].sum()))
        st.plotly_chart(px.bar(m, x="feature", y="missing", title="Missing values per feature"),
                        use_container_width=True)
        st.caption("NSL-KDD has no missing values; the pipeline still contains median / mode "
                   "imputers so that incomplete user input is handled safely.")

    with tabs[3]:
        feat = st.selectbox("Numeric feature", NUMERIC, index=NUMERIC.index("src_bytes"))
        color_by = st.radio("Colour by", ["category", "binary"], horizontal=True)
        data = df[[feat, color_by]].copy()
        xlab = feat
        if log_scale:
            data[feat] = np.log1p(data[feat].clip(lower=0))
            xlab = f"log1p({feat})"
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.histogram(data, x=feat, color=color_by, nbins=60, barmode="overlay",
                                     histnorm="probability density", color_discrete_map=COLORS,
                                     labels={feat: xlab}), use_container_width=True)
        c2.plotly_chart(px.box(data, x=color_by, y=feat, color=color_by, color_discrete_map=COLORS,
                               labels={feat: xlab}), use_container_width=True)

    with tabs[4]:
        col = st.selectbox("Categorical feature", CATEGORICAL_COLUMNS, index=1)
        top = st.slider("Top N values", 5, 40, 15)
        freq = categorical_frequencies(df, col, top=top, by="category")
        st.plotly_chart(px.bar(freq, x=col, y="count", color="category", color_discrete_map=COLORS,
                               title=f"{col} - top {top} values by category"), use_container_width=True)

    with tabs[5]:
        method = st.radio("Method", ["spearman", "pearson"], horizontal=True,
                          help="Spearman is preferred: the features are heavily skewed and non-normal.")
        default = ["duration", "src_bytes", "dst_bytes", "count", "srv_count", "serror_rate",
                   "srv_serror_rate", "rerror_rate", "same_srv_rate", "diff_srv_rate",
                   "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_serror_rate"]
        cols = st.multiselect("Features", NUMERIC, default=default, key="corr_cols")
        sample = df.sample(min(len(df), 30000), random_state=0)
        if len(cols) >= 2:
            corr = correlation_matrix(sample, method, cols)
            st.plotly_chart(px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                      aspect="auto", text_auto=".2f"), use_container_width=True)
            if df["binary"].nunique() > 1:
                tgt = sample[cols + ["binary"]].corr(method=method)["binary"].drop("binary") \
                    .sort_values(key=abs, ascending=False).rename("corr_with_attack")
                st.dataframe(tgt.to_frame())

    with tabs[6]:
        c1, c2 = st.columns(2)
        x = c1.selectbox("X", NUMERIC, index=NUMERIC.index("count"))
        y = c2.selectbox("Y", NUMERIC, index=NUMERIC.index("serror_rate"))
        s = df.sample(min(len(df), 5000), random_state=1)
        st.plotly_chart(px.scatter(s, x=x, y=y, color="category", color_discrete_map=COLORS,
                                   opacity=.5, log_x=log_scale and s[x].max() > 100,
                                   hover_data=["label", "service"]), use_container_width=True)

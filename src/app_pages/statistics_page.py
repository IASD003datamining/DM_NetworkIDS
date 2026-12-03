"""Statistical tests page: live tests on the filtered data + the report's summary tables."""
import numpy as np
import plotly.express as px
import streamlit as st

from src import statistics as stt
from src.app_pages.common import get_data, read_csv, sidebar_filters, stats_path
from src.constants import CATEGORICAL_COLUMNS
from src.eda import NUMERIC

TESTABLE = [c for c in NUMERIC if c != "num_outbound_cmds"]


def _show(result: dict):
    c = st.columns(4)
    c[0].metric("Statistic", f"{result['statistic']:.4g}")
    c[1].metric("p-value", f"{result['p_value']:.3g}")
    if "effect_size" in result and result["effect_size"] == result["effect_size"]:
        c[2].metric(result.get("effect_size_name", "effect"), f"{result['effect_size']:.3f}")
    c[3].metric("Decision (alpha=0.05)", result["decision"])
    st.caption(f"H0: {result['H0']}")


def render():
    st.title("🧪 Statistical hypothesis tests")
    df = sidebar_filters(get_data("train"), key="stats")
    if df.empty or df["binary"].nunique() < 2:
        st.warning("Select at least one normal and one attack category to run the tests.")
        return

    tab_live, tab_report = st.tabs(["Run a test", "Report tables"])
    with tab_live:
        test = st.selectbox("Test", ["Mann-Whitney U (normal vs attack)",
                                     "Kruskal-Wallis H (5 categories) + post-hoc",
                                     "Chi-square independence (categorical x class)",
                                     "Shapiro-Wilk normality",
                                     "Spearman correlation with attack"])
        if test.startswith("Chi"):
            feat = st.selectbox("Categorical feature", CATEGORICAL_COLUMNS)
            target = st.radio("Class variable", ["binary", "category"], horizontal=True)
            top_k = st.slider("Merge rare levels: keep top-k", 2, 70, 20 if feat == "service" else 10)
            r = stt.chi_square_test(df, feat, target, top_k=top_k)
            _show(r)
            ok = "✅ valid" if r["assumptions_ok"] else "⚠️ Cochran's rule violated - merge more levels"
            st.write(f"Expected counts < 5: {100 * r['share_expected_below_5']:.1f}% of cells "
                     f"(min {r['min_expected']:.2f}) - {ok}")
        else:
            feat = st.selectbox("Numeric feature", TESTABLE, index=TESTABLE.index("src_bytes"))
            if test.startswith("Mann"):
                r = stt.mann_whitney_test(df, feat)
                _show(r)
                st.write(f"Median normal = {r['median_normal']:.3g}, median attack = {r['median_attack']:.3g}")
            elif test.startswith("Kruskal"):
                if df["category"].nunique() < 3:
                    st.warning("Kruskal-Wallis needs at least 3 categories.")
                    return
                _show(stt.kruskal_test(df, feat))
                st.subheader("Pairwise post-hoc (Mann-Whitney + Holm)")
                st.dataframe(stt.pairwise_posthoc(df, feat), use_container_width=True)
            elif test.startswith("Shapiro"):
                r = stt.shapiro_test(df[feat])
                if r["p_value"] == r["p_value"]:
                    _show(r)
                sample = df[feat].sample(min(len(df), 5000), random_state=0)
                st.plotly_chart(px.histogram(np.log1p(sample.clip(lower=0)), nbins=60,
                                             title=f"log1p({feat})"), use_container_width=True)
            else:
                st.dataframe(stt.spearman_with_target(df, TESTABLE).head(20), use_container_width=True)
        st.caption("Why non-parametric tests? Shapiro-Wilk rejects normality for every "
                   "non-constant feature and Levene rejects equal variances, so ANOVA / t-test "
                   "assumptions do not hold.")

    with tab_report:
        for name, title in [("summary_tests.csv", "Summary of the main tests"),
                            ("mann_whitney_all_features.csv", "Mann-Whitney U - all features (Holm corrected)"),
                            ("kruskal_all_features.csv", "Kruskal-Wallis - all features (Holm corrected)"),
                            ("shapiro_wilk.csv", "Shapiro-Wilk normality"),
                            ("redundant_pairs.csv", "Redundant feature pairs (|rho| >= 0.9)")]:
            t = read_csv(str(stats_path("tables", name)))
            if t is not None:
                st.subheader(title)
                st.dataframe(t, use_container_width=True)

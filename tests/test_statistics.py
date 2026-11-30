import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from src import statistics as st


def test_holm_matches_definition():
    p = [0.01, 0.04, 0.03, 0.005]
    adj, rej = st.holm_correction(p)
    # sorted: .005*4=.02, .01*3=.03, .03*2=.06, .04*1=.04 -> monotone .06
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert list(rej) == [True, False, False, True]


def test_chi_square_matches_scipy(synthetic_df):
    r = st.chi_square_test(synthetic_df, "protocol_type", "binary")
    chi2, p, dof, _ = sps.chi2_contingency(pd.crosstab(synthetic_df.protocol_type, synthetic_df.binary))
    assert r["statistic"] == pytest.approx(chi2) and r["dof"] == dof
    assert 0 <= r["effect_size"] <= 1


def test_chi_square_flags_invalid_expected_counts():
    df = pd.DataFrame({"x": ["a"] * 50 + ["b", "c", "d"], "y": [0, 1] * 25 + [1, 0, 1]})
    assert st.chi_square_test(df, "x", "y")["assumptions_ok"] is False
    assert st.chi_square_test(df, "x", "y", top_k=1)["table_shape"] == "2x2"


def test_mann_whitney_detects_shift(synthetic_df):
    r = st.mann_whitney_test(synthetic_df, "src_bytes")
    assert r["p_value"] < 1e-10 and r["decision"] == "Reject H0"
    assert -1 <= r["effect_size"] <= 1


def test_mann_whitney_no_difference():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"f": rng.normal(size=400), "binary": [0, 1] * 200})
    assert st.mann_whitney_test(df, "f")["p_value"] > 0.01

def test_kruskal_and_posthoc(synthetic_df):
    r = st.kruskal_test(synthetic_df, "count")
    assert r["dof"] == synthetic_df.category.nunique() - 1
    ph = st.pairwise_posthoc(synthetic_df, "count")
    k = synthetic_df.category.nunique()
    assert len(ph) == k * (k - 1) // 2
    assert (ph["p_holm"] >= ph["p_value"]).all()


def test_shapiro_rejects_skewed_and_skips_constant():
    rng = np.random.default_rng(0)
    assert st.shapiro_test(pd.Series(rng.exponential(size=2000), name="e"))["p_value"] < 0.05
    assert np.isnan(st.shapiro_test(pd.Series([0] * 100, name="z"))["p_value"])


def test_mcnemar_identical_models():
    y = np.array([0, 1, 1, 0, 1])
    r = st.mcnemar_test(y, y, y)
    assert r["p_value"] == 1.0


def test_mcnemar_detects_better_model():
    y = np.ones(100, dtype=int)
    a = y.copy()
    b = y.copy()
    b[:30] = 0
    assert st.mcnemar_test(y, a, b)["p_value"] < 0.001


def test_full_battery_tables(synthetic_df):
    out = st.run_full_battery(synthetic_df, ["src_bytes", "count", "serror_rate"],
                              ["protocol_type", "flag"])
    assert {"summary", "shapiro", "mann_whitney", "kruskal", "spearman_target"} <= set(out)
    assert len(out["mann_whitney"]) == 3

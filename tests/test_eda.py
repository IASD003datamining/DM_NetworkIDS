from src import eda
""" hhhhhh ana youcef """
def test_overview(synthetic_df):
    ov = eda.dataset_overview(synthetic_df)
    assert ov["rows"] == len(synthetic_df) and ov["features"] == 41
    assert "num_outbound_cmds" in ov["constant_features"]


def test_class_distribution_sums_to_100(synthetic_df):
    d = eda.class_distribution(synthetic_df, "category")
    assert abs(d["percent"].sum() - 100) < 0.01
    assert list(d["category"]) == [c for c in ["Normal", "DoS", "Probe", "R2L", "U2R"] if c in set(d.category)]


def test_descriptive_and_missing(synthetic_df):
    d = eda.descriptive_stats(synthetic_df, ["src_bytes", "count"])
    assert {"mean", "median", "skewness", "zero_pct"} <= set(d.columns)
    assert eda.missing_table(synthetic_df)["missing"].sum() == 0


def test_correlation_drops_constant(synthetic_df):
    c = eda.correlation_matrix(synthetic_df)
    assert "num_outbound_cmds" not in c.columns
    assert (c.values.diagonal() == 1).all()


def test_categorical_frequencies(synthetic_df):
    f = eda.categorical_frequencies(synthetic_df, "service", top=3)
    assert len(f) == 3
    g = eda.categorical_frequencies(synthetic_df, "service", top=3, by="category")
    assert set(g.columns) == {"service", "category", "count"}


def test_log_reduces_skew(synthetic_df):
    s = eda.skewness_before_after_log(synthetic_df, ["dst_bytes"])
    assert abs(s.loc[0, "skew_log1p"]) <= abs(s.loc[0, "skew_raw"]) + 1e-9

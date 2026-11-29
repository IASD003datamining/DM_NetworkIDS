from src import validation as v


def test_requirements_flags(synthetic_df):
    r = v.check_requirements(synthetic_df)
    assert r["attributes"] == 41 and r["attributes_ok"]
    assert r["records_ok"] is False                 # 600 synthetic rows < 10,000


def test_schema_valid_and_detects_bad_rates(synthetic_df):
    assert v.check_schema(synthetic_df) == []
    bad = synthetic_df.copy()
    bad.loc[0, "serror_rate"] = 1.5
    bad.loc[1, "src_bytes"] = -3
    problems = " ".join(v.check_schema(bad))
    assert "serror_rate" in problems and "src_bytes" in problems


def test_quality_report_flags_constant(synthetic_df):
    q = v.quality_report(synthetic_df).set_index("feature")
    assert q.loc["num_outbound_cmds", "is_constant"]
    assert q["missing"].sum() == 0


def test_duplicates_detected(synthetic_df):
    dup = synthetic_df.iloc[[0, 0, 1]]
    assert v.duplicate_report(dup)["exact_duplicates"] == 1


def test_overlap_and_unseen(synthetic_df):
    train, test = synthetic_df.iloc[:400], synthetic_df.iloc[350:]
    assert v.train_test_overlap(train, test) >= 50
    test2 = test.copy()
    test2.loc[test2.index[0], "label"] = "mailbomb"
    assert "mailbomb" in v.unseen_labels(train, test2)


def test_outlier_report_columns(synthetic_df):
    o = v.outlier_report(synthetic_df, ["src_bytes", "count"])
    assert {"n_outliers", "pct_outliers", "attack_share_among_outliers"} <= set(o.columns)

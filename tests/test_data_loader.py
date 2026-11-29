import pandas as pd
import pytest

from src.constants import ALL_COLUMNS, FEATURE_COLUMNS, TRAIN_PATH
from src.data_loader import load_nsl_kdd, split_xy


def test_headerless_file_keeps_first_record(raw_file, synthetic_df):
    df = load_nsl_kdd(raw_file)
    assert len(df) == len(synthetic_df)            # header=None: no record lost
    assert list(df.columns[:len(ALL_COLUMNS)]) == ALL_COLUMNS


def test_targets_are_derived(raw_file):
    df = load_nsl_kdd(raw_file)
    assert set(df["binary"].unique()) <= {0, 1}
    assert (df.loc[df.label == "normal", "binary"] == 0).all()
    assert set(df["category"]) <= {"Normal", "DoS", "Probe", "R2L", "U2R"}


def test_unknown_label_raises(tmp_path, synthetic_df):
    bad = synthetic_df[FEATURE_COLUMNS + ["label", "difficulty"]].copy()
    bad.loc[0, "label"] = "not_an_attack"
    p = tmp_path / "bad.txt"
    bad.to_csv(p, header=False, index=False)
    with pytest.raises(ValueError, match="not_an_attack"):
        load_nsl_kdd(p)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_nsl_kdd(tmp_path / "nope.txt")


def test_split_xy_excludes_leaky_columns(synthetic_df):
    X, y = split_xy(synthetic_df, "binary")
    assert list(X.columns) == FEATURE_COLUMNS
    for leaky in ("label", "difficulty", "binary", "category"):
        assert leaky not in X.columns
    with pytest.raises(ValueError):
        split_xy(synthetic_df, "label")


@pytest.mark.skipif(not TRAIN_PATH.exists(), reason="raw data not available")
def test_real_training_file_shape():
    df = load_nsl_kdd(TRAIN_PATH)
    assert df.shape[0] == 125_973
    assert isinstance(df, pd.DataFrame)

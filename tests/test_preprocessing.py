import numpy as np
import pandas as pd
import pytest

from src.constants import FEATURE_COLUMNS
from src.data_loader import split_xy
from src.preprocessing import build_preprocessor, feature_groups, get_feature_names


def test_groups_partition_features():
    log_cols, plain, cat, dropped = feature_groups()
    used = set(log_cols) | set(plain) | set(cat) | set(dropped)
    assert used == set(FEATURE_COLUMNS)
    assert not set(log_cols) & set(plain)
    assert "num_outbound_cmds" in dropped


def test_standard_output_is_scaled(synthetic_df):
    X, _ = split_xy(synthetic_df, "binary")
    pre = build_preprocessor().fit(X)
    Z = pre.transform(X)
    names = get_feature_names(pre)
    assert Z.shape == (len(X), len(names))
    num_idx = [i for i, n in enumerate(names) if n in ("src_bytes", "count")]
    assert np.allclose(Z[:, num_idx].mean(axis=0), 0, atol=1e-6)
    assert "num_outbound_cmds" not in names
    assert any(n.startswith("service_") for n in names)


def test_minmax_is_non_negative(synthetic_df):
    X, _ = split_xy(synthetic_df, "binary")
    Z = build_preprocessor("minmax").fit_transform(X)
    assert Z.min() >= 0


def test_unknown_category_and_missing_values_do_not_crash(synthetic_df):
    X, _ = split_xy(synthetic_df, "binary")
    pre = build_preprocessor().fit(X)
    new = X.head(2).copy()
    new.loc[new.index[0], "service"] = "never_seen_service"
    new.loc[new.index[1], "src_bytes"] = np.nan
    out = pre.transform(new)
    assert np.isfinite(out).all()


def test_fit_uses_training_data_only(synthetic_df):
    """Scaler statistics must come from the data passed to fit (no leakage)."""
    X, _ = split_xy(synthetic_df, "binary")
    a, b = X.iloc[:300], X.iloc[300:]
    pre = build_preprocessor().fit(a)
    scaler = pre.named_transformers_["num"].named_steps["scale"]
    plain = pre.transformers_[1][2]
    assert np.allclose(scaler.mean_, a[plain].mean().to_numpy())
    assert not np.allclose(scaler.mean_, pd.concat([a, b])[plain].mean().to_numpy())


def test_invalid_scaler():
    with pytest.raises(ValueError):
        build_preprocessor("robust")

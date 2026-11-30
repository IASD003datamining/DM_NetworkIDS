import numpy as np
import pandas as pd
import pytest

from src.constants import FEATURE_COLUMNS
from src.data_loader import split_xy
from src.inference import (InputValidationError, example_records, model_path,
                           predict, validate_records)
from src.models import get_model_specs


@pytest.fixture(scope="module")
def fitted(synthetic_df):
    X, y = split_xy(synthetic_df, "binary")
    pipe = get_model_specs()["random_forest"].pipeline()
    pipe.set_params(model__n_estimators=20)
    return pipe.fit(X, y)


def test_examples_are_valid():
    ex = example_records()
    assert list(ex.columns) == FEATURE_COLUMNS
    validate_records(ex)


def test_predict_returns_label_and_probabilities(fitted):
    res = predict(example_records(), "binary", pipeline=fitted)
    assert set(res["prediction"]) <= {"normal", "attack"}
    assert np.allclose(res[["p_normal", "p_attack"]].sum(axis=1), 1)
    assert res.loc["neptune_syn_flood", "prediction"] == "attack"
    assert res.loc["normal_http", "prediction"] == "normal"


@pytest.mark.parametrize("column,value,msg", [
    ("serror_rate", 1.7, "rates must be in"),
    ("src_bytes", -5, "negative"),
    ("logged_in", 3, "0 or 1"),
    ("count", 9999, "protocol limit"),
    ("dst_bytes", "abc", "non-numeric"),
])
def test_invalid_values_are_rejected(column, value, msg):
    bad = example_records().copy()
    bad[column] = bad[column].astype(object)
    bad.iloc[0, bad.columns.get_loc(column)] = value
    with pytest.raises(InputValidationError, match=msg):
        validate_records(bad)


def test_missing_column_rejected():
    with pytest.raises(InputValidationError, match="missing columns"):
        validate_records(example_records().drop(columns=["flag"]))


def test_unknown_category_rejected_when_whitelist_given():
    rec = example_records().copy()
    rec.iloc[0, rec.columns.get_loc("service")] = "quantum_teleport"
    with pytest.raises(InputValidationError, match="unknown service"):
        validate_records(rec, {"service": ["http", "private"]})


def test_extra_columns_are_ignored_and_order_restored():
    rec = example_records()
    shuffled = rec[list(reversed(FEATURE_COLUMNS))].assign(comment="x")
    out = validate_records(shuffled)
    assert list(out.columns) == FEATURE_COLUMNS


def test_model_path_rejects_unknown_task():
    with pytest.raises(ValueError):
        model_path("regression")
    assert model_path("binary").name.endswith(".joblib")


def test_batch_prediction_keeps_index(fitted, synthetic_df):
    X = synthetic_df[FEATURE_COLUMNS].head(50)
    res = predict(X, "binary", pipeline=fitted)
    assert len(res) == 50 and (res.index == X.index).all()
    assert isinstance(res, pd.DataFrame)


def test_threshold_changes_operating_point(fitted):
    rec = example_records()
    strict = predict(rec, "binary", pipeline=fitted, threshold=1.01)   # never alert
    eager = predict(rec, "binary", pipeline=fitted, threshold=0.0)     # always alert
    assert set(strict["prediction"]) == {"normal"}
    assert set(eager["prediction"]) == {"attack"}

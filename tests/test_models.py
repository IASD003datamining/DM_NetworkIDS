import pytest
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid, StratifiedKFold, cross_val_score

from src.data_loader import split_xy
from src.models import get_model_specs
from src.train import encode_target, stratified_subsample

SPECS = get_model_specs()
REQUIRED = {"zero_r", "knn", "decision_tree", "random_forest", "naive_bayes_gaussian", "svm"}


def test_all_course_models_present():
    assert REQUIRED <= set(SPECS)


def test_zero_r_is_not_tuned_and_others_are():
    assert SPECS["zero_r"].param_grid == {}
    for name, spec in SPECS.items():
        if name != "zero_r":
            assert len(ParameterGrid(spec.param_grid)) >= 2, name


def test_svm_grid_compares_three_kernels():
    kernels = {k for g in SPECS["svm"].param_grid for k in g["model__kernel"]}
    assert kernels == {"linear", "rbf", "poly"}


def test_tree_grid_covers_gini_entropy_and_pruning():
    g = SPECS["decision_tree"].param_grid
    assert set(g["model__criterion"]) == {"gini", "entropy"}
    assert any(a > 0 for a in g["model__ccp_alpha"])


@pytest.mark.parametrize("name", sorted(SPECS))
def test_every_pipeline_fits_and_predicts(name, synthetic_df):
    X, y_raw = split_xy(synthetic_df, "binary")
    y, _ = encode_target(y_raw, "binary")
    pipe = SPECS[name].pipeline()
    params = list(ParameterGrid(SPECS[name].param_grid))[0] if SPECS[name].param_grid else {}
    pipe.set_params(**params).fit(X, y)
    assert set(pipe.predict(X.head(20))) <= {0, 1}


def test_every_param_name_is_valid():
    for name, spec in SPECS.items():
        valid = spec.pipeline().get_params()
        for grid in ParameterGrid(spec.param_grid):
            assert set(grid) <= set(valid), name


def test_non_trivial_models_beat_zero_r(synthetic_df):
    X, y_raw = split_xy(synthetic_df, "binary")
    y, _ = encode_target(y_raw, "binary")
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    base = cross_val_score(SPECS["zero_r"].pipeline(), X, y, cv=cv, scoring="f1_macro").mean()
    tree = cross_val_score(clone(SPECS["decision_tree"].pipeline()), X, y, cv=cv, scoring="f1_macro").mean()
    assert tree > base + 0.3


def test_multiclass_encoding_and_subsample(synthetic_df):
    X, y_raw = split_xy(synthetic_df, "category")
    y, classes = encode_target(y_raw, "category")
    assert classes == ["Normal", "DoS", "Probe", "R2L", "U2R"]
    Xs, ys = stratified_subsample(X, y, 200)
    assert len(Xs) == 200 and set(ys) == set(y)

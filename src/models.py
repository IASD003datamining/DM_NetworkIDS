"""Model zoo and hyper-parameter grids (Track A - supervised classification).

Every model is a full Pipeline(preprocess -> classifier) so that scaling and
one-hot encoding are refitted inside each CV fold (no data leakage).

Models required by the course:
    Zero-R (DummyClassifier, most frequent class)  - baseline, not tuned
    K-Nearest Neighbors   - effect of K, distance metric, weighting
    Decision Tree (CART)  - gini vs entropy (information gain), cost-complexity pruning
    Random Forest         - n_estimators, max_features, depth, class_weight
    Naive Bayes           - GaussianNB (var_smoothing) and MultinomialNB (Laplace alpha)
    SVM                   - linear / RBF / polynomial kernels, C and gamma
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.constants import RANDOM_STATE
from src.preprocessing import build_preprocessor


@dataclass
class ModelSpec:
    name: str
    display_name: str
    estimator: object
    param_grid: dict = field(default_factory=dict)
    scaler: str = "standard"
    # Models whose training cost is super-linear in n are tuned on a
    # stratified subsample (documented in the report).
    tune_on_subsample: bool = False
    search: str = "grid"          # "grid" or "random"
    n_iter: int = 20              # only for random search

    def pipeline(self) -> Pipeline:
        return Pipeline([("preprocess", build_preprocessor(self.scaler)),
                         ("model", self.estimator)])


def get_model_specs() -> dict[str, ModelSpec]:
    rs = RANDOM_STATE
    specs = [
        ModelSpec("zero_r", "Zero-R (baseline)",
                  DummyClassifier(strategy="most_frequent")),
        ModelSpec("knn", "K-Nearest Neighbors",
                  KNeighborsClassifier(n_jobs=-1),
                  {"model__n_neighbors": [1, 3, 5, 7, 11, 15],
                   "model__weights": ["uniform", "distance"],
                   "model__metric": ["euclidean", "manhattan"]},
                  tune_on_subsample=True),
        ModelSpec("decision_tree", "Decision Tree (CART)",
                  DecisionTreeClassifier(random_state=rs),
                  {"model__criterion": ["gini", "entropy"],
                   "model__max_depth": [10, 20, None],
                   "model__min_samples_leaf": [1, 5],
                   "model__ccp_alpha": [0.0, 1e-5, 1e-4, 1e-3],
                   "model__class_weight": [None, "balanced"]}),
        ModelSpec("random_forest", "Random Forest",
                  RandomForestClassifier(random_state=rs, n_jobs=-1),
                  {"model__n_estimators": [100, 200],
                   "model__max_depth": [20, None],
                   "model__max_features": ["sqrt", "log2"],
                   "model__min_samples_leaf": [1, 2],
                   "model__class_weight": [None, "balanced_subsample"]}),
        ModelSpec("naive_bayes_gaussian", "Gaussian Naive Bayes",
                  GaussianNB(),
                  {"model__var_smoothing": list(np.logspace(-11, -1, 11))}),
        ModelSpec("naive_bayes_multinomial", "Multinomial Naive Bayes (Laplace)",
                  MultinomialNB(),
                  {"model__alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]},
                  scaler="minmax"),
        ModelSpec("svm", "Support Vector Machine",
                  SVC(random_state=rs, cache_size=1000),
                  [{"model__kernel": ["linear"], "model__C": [0.1, 1, 10]},
                   {"model__kernel": ["rbf"], "model__C": [1, 10, 100],
                    "model__gamma": ["scale", 0.01, 0.1]},
                   {"model__kernel": ["poly"], "model__degree": [2, 3],
                    "model__C": [1, 10], "model__gamma": ["scale"]}],
                  tune_on_subsample=True),
    ]
    return {s.name: s for s in specs}


MODEL_NAMES = list(get_model_specs())

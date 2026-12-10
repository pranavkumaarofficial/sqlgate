"""Factory for the five classifiers and the two baselines (Step 5).

Each entry gives an unfitted scikit-learn pipeline and a small hyperparameter grid. The grid is
searched by inner cross-validation on the training databases only (see train.py), never on the test
database.

The two baselines are the "threshold on one signal" gates that every model must beat (CLAUDE.md §6).
They are a logistic regression on a single feature, so their ranking (ROC-AUC) is exactly that of
the feature, and their probabilities are calibrated the same way as the real models.
"""

from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

CLASSIFIERS = ["naive_bayes", "logistic_regression", "decision_tree", "random_forest", "mlp"]

# Baseline name -> the single feature it thresholds.
BASELINES = {
    "baseline_agreement": "agree_top",          # size of the served group (0-5)
    "baseline_logprob": "conf_served_mean_lp",  # mean token log-prob of the served SQL
}


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Keep the listed columns of a DataFrame (used by the single-feature baselines)."""

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[self.columns].to_numpy()


def make_classifier(name: str, seed: int = 42) -> tuple[Pipeline, dict[str, list[Any]]]:
    """(unfitted pipeline, hyperparameter grid) for a classifier or baseline name."""
    if name in BASELINES:
        pipe = Pipeline([("select", ColumnSelector([BASELINES[name]])),
                         ("clf", LogisticRegression(C=1e6, max_iter=1000))])
        return pipe, {}
    if name == "naive_bayes":
        return Pipeline([("clf", GaussianNB())]), {"clf__var_smoothing": [1e-9, 1e-6, 1e-3]}
    if name == "logistic_regression":
        pipe = Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=5000, random_state=seed))])
        return pipe, {"clf__C": [0.01, 0.1, 1.0, 10.0]}
    if name == "decision_tree":
        pipe = Pipeline([("clf", DecisionTreeClassifier(random_state=seed))])
        return pipe, {"clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [10, 30]}
    if name == "random_forest":
        pipe = Pipeline([("clf", RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1))])
        return pipe, {"clf__max_depth": [None, 8], "clf__min_samples_leaf": [5, 20]}
    if name == "mlp":
        pipe = Pipeline([("scale", StandardScaler()),
                         ("clf", MLPClassifier(max_iter=2000, early_stopping=True, random_state=seed))])
        return pipe, {"clf__hidden_layer_sizes": [(32,), (64, 32)], "clf__alpha": [1e-3, 1e-1, 1.0]}
    raise ValueError(f"unknown classifier {name!r}; expected one of {CLASSIFIERS + list(BASELINES)}")

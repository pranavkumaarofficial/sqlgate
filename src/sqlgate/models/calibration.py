"""Probability calibration (Platt / isotonic) and calibration diagnostics.

A calibrator is fitted on out-of-fold scores from the training databases only (train.py), then
applied to the test database's scores. It never sees a test-fold label.

Scores are asinh(log-odds), with log-odds = log P(1) - log P(0), not probabilities: Naive Bayes gives
probabilities of exactly 0 or 1 in floating point (log-odds of +-1e5), which would tie and lose their
ranking. asinh keeps the order, is close to linear for ordinary log-odds (|x| < 2) and compresses
extreme ones logarithmically, so a few very confident wrong answers cannot flatten the Platt fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

LOG_ZERO = -1e9  # stands in for log(0) = -inf (pure tree leaves); finite log-probs are kept as they are


def log_odds_from_log_proba(lp: np.ndarray) -> np.ndarray:
    """asinh(log P(1) - log P(0)) from predict_log_proba output: finite, order-preserving."""
    lp = np.nan_to_num(np.asarray(lp, dtype=float), neginf=LOG_ZERO)
    return np.arcsinh(lp[:, 1] - lp[:, 0])


def proba_method(model) -> str:
    """predict_log_proba for Naive Bayes (its probabilities round to exactly 0 or 1, its log-probs do
    not); predict_proba for the others, whose log-probs would only be log(proba), with log(0) warnings."""
    from sklearn.naive_bayes import GaussianNB

    final = model.steps[-1][1] if hasattr(model, "steps") else model
    return "predict_log_proba" if isinstance(final, GaussianNB) else "predict_proba"


def to_log_proba(out: np.ndarray, method: str) -> np.ndarray:
    if method == "predict_log_proba":
        return out
    with np.errstate(divide="ignore"):
        return np.log(out)


def log_odds(model, X) -> np.ndarray:
    """Calibration score of a fitted classifier: asinh of its log-odds of being correct."""
    m = proba_method(model)
    return log_odds_from_log_proba(to_log_proba(getattr(model, m)(X), m))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -700, 700)))


@dataclass
class Calibrator:
    method: str
    model: object

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        if self.method == "none":
            return sigmoid(np.sinh(scores))
        if self.method == "platt":
            return self.model.predict_proba(scores.reshape(-1, 1))[:, 1]
        return np.clip(self.model.predict(scores), 0.0, 1.0)


def fit_calibrator(scores: np.ndarray, y: np.ndarray, method: str = "platt") -> Calibrator:
    """Map scores (asinh log-odds) to calibrated P(correct). method: platt, isotonic or none."""
    scores, y = np.asarray(scores, dtype=float), np.asarray(y)
    if method == "none":
        return Calibrator("none", None)
    if method == "platt":
        return Calibrator("platt", LogisticRegression(C=1e6, max_iter=1000).fit(scores.reshape(-1, 1), y))
    if method == "isotonic":
        return Calibrator("isotonic", IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(scores, y))
    raise ValueError(f"unknown calibration {method!r}")


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE with equal-width bins: sum over bins of (bin share) * |mean label - mean probability|."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[tuple[float, float, float, int]]:
    """Per non-empty bin: (bin low edge, mean probability, observed accuracy, count)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return [(b / n_bins, float(p[bins == b].mean()), float(y[bins == b].mean()), int((bins == b).sum()))
            for b in range(n_bins) if (bins == b).any()]

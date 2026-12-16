"""Choose thresholds for a target risk and map scores to serve / repair / abstain (Step 6).

The gate reads the calibrated P(correct) of the served answer:

    P >= serve_threshold                     -> serve
    abstain_below <= P < serve_threshold     -> repair (Step 7), then re-check
    P < abstain_below                        -> abstain at once (only if abstain_below is set)

serve_threshold is chosen on training-database predictions only, for a target risk (the largest
error rate allowed among served answers), in one of two ways:

    empirical  the lowest threshold whose served error rate is <= target_risk
    ucb        the lowest threshold whose served error rate is <= target_risk with 95% confidence
               (one-sided Clopper-Pearson upper bound). More conservative: it serves less, but the
               target holds more often on a new database.

Until the repair agent exists, everything that is not served counts as abstained.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta

from sqlgate.models.evaluate import risk_coverage_curve, threshold_for_risk

SERVE, REPAIR, ABSTAIN = "serve", "repair", "abstain"
THRESHOLD_METHODS = ["empirical", "ucb"]


def clopper_pearson_upper(errors: np.ndarray, n: np.ndarray, confidence: float = 0.95) -> np.ndarray:
    """One-sided upper confidence bound on an error rate, from `errors` out of `n`."""
    errors, n = np.asarray(errors, dtype=float), np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore"):
        ub = beta.ppf(confidence, errors + 1, n - errors)
    return np.where(errors >= n, 1.0, ub)


def choose_threshold(y: np.ndarray, p: np.ndarray, target_risk: float, method: str = "empirical",
                     confidence: float = 0.95) -> float:
    """Serve threshold from (training) labels and calibrated probabilities. inf = serve nothing."""
    if method == "empirical":
        return threshold_for_risk(y, p, target_risk)
    if method == "ucb":
        p = np.asarray(p, dtype=float)
        cov, risk = risk_coverage_curve(y, p)
        k = np.arange(1, len(p) + 1)
        ok = np.flatnonzero(clopper_pearson_upper(np.round(risk * k), k, confidence) <= target_risk)
        return float(np.sort(p)[::-1][ok.max()]) if len(ok) else float("inf")
    raise ValueError(f"unknown threshold method {method!r}; expected one of {THRESHOLD_METHODS}")


def decide(p: np.ndarray, serve_threshold: float, abstain_below: float | None = None) -> np.ndarray:
    """serve / repair / abstain for each calibrated probability."""
    p = np.asarray(p, dtype=float)
    out = np.where(p >= serve_threshold, SERVE, REPAIR).astype(object)
    if abstain_below is not None:
        out[(p < abstain_below) & (out == REPAIR)] = ABSTAIN
    return out


def outcome_metrics(y: np.ndarray, decision: np.ndarray) -> dict[str, float]:
    """What the gate achieves if nothing it does not serve is answered (no repair yet)."""
    y, decision = np.asarray(y), np.asarray(decision)
    served = decision == SERVE
    n = len(y)
    return {
        "n": n,
        "coverage": served.mean(),
        "served_risk": 1 - y[served].mean() if served.any() else float("nan"),
        "served_correct": int(y[served].sum()),
        "wrong_served": int((served & (y == 0)).sum()),
        "correct_withheld": int((~served & (y == 1)).sum()),
        "to_repair": int((decision == REPAIR).sum()),
        "abstained": int((decision == ABSTAIN).sum()),
    }


@dataclass
class DecisionGate:
    """A fitted classifier + calibrator + thresholds: what the serving path loads."""

    model: Any
    calibrator: Any
    feature_columns: list[str]
    serve_threshold: float
    abstain_below: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def probability(self, features: pd.DataFrame) -> np.ndarray:
        from sqlgate.models.calibration import log_odds

        return self.calibrator(log_odds(self.model, features[self.feature_columns]))

    def decide(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(calibrated P(correct), serve / repair / abstain) for each row of a feature table."""
        p = self.probability(features)
        return p, decide(p, self.serve_threshold, self.abstain_below)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "DecisionGate":
        return joblib.load(path)

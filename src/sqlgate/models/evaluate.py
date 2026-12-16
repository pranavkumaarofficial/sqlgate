"""Metrics: ROC-AUC, PR-AUC, Brier, ECE, accuracy, and risk-coverage curves.

"Risk" is the error rate among the answers the gate serves; "coverage" is the share it serves.
Serving the most confident answers first traces the risk-coverage curve; AURC is its area (lower is
better). The best possible AURC (a perfect ranking) is reported next to it for reference.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from sqlgate.models.calibration import expected_calibration_error


def risk_coverage_curve(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(coverage, risk) when serving the k most confident answers, k = 1..n (ties broken stably)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="stable")
    errors = np.cumsum(1 - y[order])
    k = np.arange(1, len(y) + 1)
    return k / len(y), errors / k


def aurc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the risk-coverage curve (mean risk over all coverage levels)."""
    return float(risk_coverage_curve(y, p)[1].mean())


def threshold_for_risk(y: np.ndarray, p: np.ndarray, max_risk: float) -> float:
    """Lowest probability threshold whose served error rate on (y, p) is <= max_risk.

    Call it on training-fold (out-of-fold) predictions only, then apply the threshold to the test
    fold. Returns inf (serve nothing) if no threshold meets the target."""
    p = np.asarray(p, dtype=float)
    cov, risk = risk_coverage_curve(y, p)
    ok = np.flatnonzero(risk <= max_risk)
    if not len(ok):
        return float("inf")
    return float(np.sort(p)[::-1][ok.max()])


def coverage_at_risk(y: np.ndarray, p: np.ndarray, max_risk: float) -> float:
    """Largest coverage whose served error rate is <= max_risk. The threshold is chosen on the same
    labels, so this is an upper bound (an oracle), for analysis only; report threshold_for_risk."""
    cov, risk = risk_coverage_curve(y, p)
    ok = risk <= max_risk
    return float(cov[ok].max()) if ok.any() else 0.0


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    both = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "pos_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if both else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "accuracy": float(((p >= 0.5) == y).mean()),
        "aurc": aurc(y, p),
        "aurc_optimal": aurc(y, y.astype(float)),
    }


def bootstrap_auc_diff(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 1000,
                       seed: int = 42) -> tuple[float, float, float]:
    """ROC-AUC(a) - ROC-AUC(b) on the same questions, with a 95% paired bootstrap interval."""
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    point = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def database_bootstrap(db_ids: np.ndarray, stat, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """stat(row_indices) on all rows, with a 95% interval from resampling whole databases.

    Questions about one database are not independent, so resampling questions gives intervals that are
    too narrow. Here each resample draws databases with replacement and keeps all their rows. With only
    11 databases the interval is itself approximate: read it next to the per-database differences."""
    db_ids = np.asarray(db_ids)
    rows = [np.flatnonzero(db_ids == d) for d in sorted(set(db_ids.tolist()))]
    rng = np.random.default_rng(seed)
    vals = [stat(np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(stat(np.arange(len(db_ids)))), float(lo), float(hi)

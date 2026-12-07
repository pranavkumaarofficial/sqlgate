"""Train classifiers with database-disjoint cross-validation (Step 5).

Outer loop: the 11 leave-one-database-out folds. For each fold, using the 10 training databases only:

  1. choose hyperparameters by inner leave-one-database-out CV (ROC-AUC),
  2. get out-of-fold scores on the training databases with the chosen settings (inner LODO again),
  3. fit the calibrator on those out-of-fold scores,
  4. refit the model on all training databases.

Then score the test database once. The test database's labels are only used afterwards, to compute
the reported metrics (CLAUDE.md §7 rules 1-3).

The model name "auto" also chooses the classifier itself inside the training databases: every
classifier is fitted as above and the one with the best out-of-fold ROC-AUC is kept. This is how
the decision gate (Step 6) picks its model without looking at the test database.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, cross_val_predict

from sqlgate.data.splits import leave_one_database_out
from sqlgate.models.calibration import (Calibrator, fit_calibrator, log_odds, log_odds_from_log_proba,
                                       proba_method, to_log_proba)
from sqlgate.models.classifiers import CLASSIFIERS, make_classifier
from sqlgate.models.evaluate import threshold_for_risk


@dataclass
class FittedGate:
    name: str
    model: Any
    calibrator: Calibrator
    params: dict[str, Any] = field(default_factory=dict)
    oof_score: np.ndarray | None = None  # out-of-fold log-odds on the training databases
    oof_cal: np.ndarray | None = None

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(uncalibrated P(correct), calibrated P(correct))."""
        return self.model.predict_proba(X)[:, 1], self.calibrator(log_odds(self.model, X))


def fit_gate(name: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, seed: int = 42,
             calibration: str = "platt", n_jobs: int = -1,
             candidates: list[str] | None = None) -> FittedGate:
    """Tune, calibrate and fit one classifier on training data only (rows grouped by database).
    name="auto": fit every classifier in `candidates` (default: all five), keep the best by
    out-of-fold ROC-AUC on these training databases."""
    if name == "auto":
        fits = [fit_gate(c, X, y, groups, seed, calibration, n_jobs) for c in (candidates or CLASSIFIERS)]
        aucs = {f.name: roc_auc_score(y, f.oof_score) for f in fits}
        best = max(fits, key=lambda f: aucs[f.name])
        best.params = {"model": best.name, **best.params,
                       "inner_auc": {k: round(v, 4) for k, v in aucs.items()}}
        return best
    est, grid = make_classifier(name, seed)
    inner = LeaveOneGroupOut()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        params: dict[str, Any] = {}
        if grid:
            gs = GridSearchCV(est, grid, cv=inner, scoring="roc_auc", n_jobs=n_jobs, refit=False)
            gs.fit(X, y, groups=groups)
            params = gs.best_params_
            est = clone(est).set_params(**params)
        m = proba_method(est)
        out = cross_val_predict(clone(est), X, y, groups=groups, cv=inner, method=m, n_jobs=n_jobs)
        oof = log_odds_from_log_proba(to_log_proba(out, m))
        cal = fit_calibrator(oof, y, calibration)
        est.fit(X, y)
    return FittedGate(name, est, cal, params, oof, cal(oof))


def lodo_predictions(name: str, X: pd.DataFrame, y: np.ndarray, db_ids: np.ndarray, seed: int = 42,
                     calibration: str = "platt", target_risk: float = 0.10, n_jobs: int = -1,
                     oof_out: list[pd.DataFrame] | None = None) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Out-of-database predictions for every row: one row per question, scored by the fold that held
    its database out. Returns (predictions with columns row, test_db, p_raw, p_cal, threshold;
    params per fold). `threshold` is the fold's serving threshold for target_risk, chosen on the
    training databases' out-of-fold probabilities.

    If `oof_out` is a list, one DataFrame per fold is appended to it with the training rows'
    out-of-fold calibrated probabilities (columns test_db, row, p_cal), so thresholds can be chosen
    in other ways later (Step 6) without touching the test database."""
    out, params = [], {}
    for db, tr, te in leave_one_database_out(db_ids):
        gate = fit_gate(name, X.iloc[tr], y[tr], db_ids[tr], seed, calibration, n_jobs)
        raw, cal = gate.predict(X.iloc[te])
        thr = threshold_for_risk(y[tr], gate.oof_cal, target_risk)
        out.append(pd.DataFrame({"row": te, "test_db": db, "p_raw": raw, "p_cal": cal, "threshold": thr}))
        params[db] = gate.params
        if oof_out is not None:
            oof_out.append(pd.DataFrame({"test_db": db, "row": tr, "p_cal": gate.oof_cal}))
    pred = pd.concat(out).sort_values("row").reset_index(drop=True)
    assert len(pred) == len(X) and pred["row"].is_unique, "every row must be scored exactly once"
    return pred, params

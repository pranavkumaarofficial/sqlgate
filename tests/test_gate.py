import numpy as np
import pandas as pd
import pytest

from sqlgate.decision.gate import (ABSTAIN, REPAIR, SERVE, DecisionGate, choose_threshold, clopper_pearson_upper,
                                   decide, outcome_metrics)
from sqlgate.models.train import fit_gate, lodo_predictions
from tests.test_models import toy_data


def test_clopper_pearson():
    assert clopper_pearson_upper(0, 10)[()] == pytest.approx(1 - 0.05 ** (1 / 10))  # closed form for 0 errors
    assert clopper_pearson_upper(5, 5)[()] == 1.0
    assert clopper_pearson_upper(1, 100)[()] > 0.01


def test_thresholds():
    y = np.array([1] * 20 + [0, 1, 0, 0])
    p = np.linspace(1, 0.01, len(y))
    t_emp = choose_threshold(y, p, 0.10, "empirical")
    assert t_emp == pytest.approx(p[22])          # 2 errors in the top 23 = 8.7%; top 24 = 12.5%
    assert choose_threshold(y, p, 0.10, "ucb") > t_emp  # stricter: serves fewer
    assert choose_threshold(np.zeros(5), p[:5], 0.10, "ucb") == float("inf")
    with pytest.raises(ValueError):
        choose_threshold(y, p, 0.1, "magic")


def test_decide_and_outcomes():
    p = np.array([0.9, 0.5, 0.1])
    assert list(decide(p, 0.8)) == [SERVE, REPAIR, REPAIR]
    assert list(decide(p, 0.8, abstain_below=0.2)) == [SERVE, REPAIR, ABSTAIN]
    m = outcome_metrics(np.array([1, 1, 0]), decide(p, 0.8, 0.2))
    assert (m["served_risk"], m["correct_withheld"], m["to_repair"], m["abstained"]) == (0, 1, 1, 1)


def test_auto_picks_a_classifier_and_gate_roundtrips(tmp_path):
    X, y, g = toy_data()
    fit = fit_gate("auto", X, y, g, candidates=["logistic_regression", "naive_bayes"], n_jobs=1)
    assert fit.params["model"] in {"logistic_regression", "naive_bayes"} and fit.name == fit.params["model"]
    gate = DecisionGate(fit.model, fit.calibrator, list(X.columns), 0.7)
    gate.save(tmp_path / "gate.joblib")
    p, dec = DecisionGate.load(tmp_path / "gate.joblib").decide(X.assign(extra=1))  # extra columns ignored
    assert np.all((p >= 0.7) == (dec == SERVE))


def test_oof_export_never_includes_the_test_database():
    X, y, g = toy_data()
    oof: list[pd.DataFrame] = []
    lodo_predictions("baseline_agreement", X, y, g, n_jobs=1, oof_out=oof)
    for d in oof:
        assert not (g[d["row"]] == d["test_db"].iloc[0]).any()

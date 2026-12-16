import numpy as np
import pandas as pd
import pytest

from sqlgate.models.calibration import expected_calibration_error, fit_calibrator
from sqlgate.models.classifiers import BASELINES, CLASSIFIERS, make_classifier
from sqlgate.models.evaluate import aurc, coverage_at_risk, database_bootstrap, metrics, risk_coverage_curve, threshold_for_risk
from sqlgate.models.train import fit_gate, lodo_predictions


def toy_data(n_db=4, n=60, seed=0):
    """Rows grouped by database; label depends on agree_top plus noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_db):
        for _ in range(n):
            a = rng.integers(0, 6)
            rows.append({"agree_top": a, "conf_served_mean_lp": rng.normal(-0.3, 0.1), "noise": rng.normal(),
                         "db": f"db{k}", "label": int(rng.random() < a / 5)})
    d = pd.DataFrame(rows)
    return d[["agree_top", "conf_served_mean_lp", "noise"]], d["label"].to_numpy(), d["db"].to_numpy()


def test_every_model_builds():
    for name in CLASSIFIERS + list(BASELINES):
        est, grid = make_classifier(name)
        assert hasattr(est, "fit") and isinstance(grid, dict)
    with pytest.raises(ValueError):
        make_classifier("svm")


def test_ece_and_calibrators():
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y, np.array([0.0, 0.0, 1.0, 1.0])) == pytest.approx(0.0)
    assert expected_calibration_error(y, np.array([1.0, 1.0, 0.0, 0.0])) == pytest.approx(1.0)
    s = np.linspace(-3, 3, 200)  # log-odds
    yy = (np.random.default_rng(1).random(200) < 1 / (1 + np.exp(-s))).astype(int)
    for method in ["platt", "isotonic"]:
        out = fit_calibrator(s, yy, method)(s)
        assert out.min() >= 0 and out.max() <= 1
        assert np.all(np.diff(out) >= -1e-9)  # monotone: calibration never reorders answers


def test_risk_coverage():
    y = np.array([1, 1, 0, 0])
    cov, risk = risk_coverage_curve(y, np.array([0.9, 0.8, 0.2, 0.1]))
    assert list(cov) == [0.25, 0.5, 0.75, 1.0] and list(risk) == [0, 0, pytest.approx(1 / 3), 0.5]
    assert aurc(y, y.astype(float)) < aurc(y, 1 - y.astype(float))
    assert coverage_at_risk(y, np.array([0.9, 0.8, 0.2, 0.1]), 0.0) == 0.5
    assert threshold_for_risk(y, np.array([0.9, 0.8, 0.2, 0.1]), 0.0) == 0.8
    assert threshold_for_risk(np.array([0, 0]), np.array([0.9, 0.8]), 0.1) == float("inf")
    m = metrics(y, np.array([0.9, 0.8, 0.2, 0.1]))
    assert m["roc_auc"] == 1.0 and m["aurc"] == pytest.approx(m["aurc_optimal"])


def test_extreme_scores_keep_their_order():
    """Naive Bayes gives probabilities that round to exactly 0 or 1; log-odds must keep them apart."""
    from sklearn.naive_bayes import GaussianNB

    from sqlgate.models.calibration import log_odds

    nb = GaussianNB().fit(np.array([[0.0], [0.1], [10.0], [10.1]]), [0, 0, 1, 1])
    X = np.array([[20.0], [30.0], [40.0]])
    assert (nb.predict_proba(X)[:, 1] == 1.0).all()           # all tied at exactly 1
    assert np.all(np.diff(log_odds(nb, X)) > 0)                 # still strictly ordered


def test_baseline_ranks_like_its_feature():
    X, y, g = toy_data()
    gate = fit_gate("baseline_agreement", X, y, g)
    raw, _ = gate.predict(X)
    order = np.argsort(X["agree_top"].to_numpy(), kind="stable")
    assert np.all(np.diff(raw[order]) >= -1e-12)


def test_lodo_scores_each_row_once_with_unseen_database(monkeypatch):
    X, y, g = toy_data()
    seen = []
    import sqlgate.models.train as train

    real_fit = train.fit_gate

    def spy(name, X_tr, y_tr, groups, *a, **k):
        seen.append(set(groups))
        return real_fit(name, X_tr, y_tr, groups, *a, **k)

    monkeypatch.setattr(train, "fit_gate", spy)
    pred, params = lodo_predictions("logistic_regression", X, y, g, n_jobs=1)
    assert len(pred) == len(X) and pred["row"].is_unique and len(params) == 4
    for db, train_dbs in zip(sorted(set(g)), seen):
        assert db not in train_dbs  # the test database never reaches training, tuning or calibration
    assert (pred.groupby("test_db")["threshold"].nunique() == 1).all()
    assert metrics(y, pred["p_cal"])["roc_auc"] > 0.7


def test_database_bootstrap_resamples_whole_databases():
    dbs = np.array(["a"] * 50 + ["b"] * 50)
    x = np.array([0.0] * 50 + [1.0] * 50)
    sizes = set()

    def stat(i):
        sizes.add(x[i].mean())
        return x[i].mean()

    point, lo, hi = database_bootstrap(dbs, stat, n_boot=200)
    assert point == 0.5 and (lo, hi) == (0.0, 1.0)
    assert sizes == {0.0, 0.5, 1.0}  # only whole databases are drawn: never a partial mix
    assert database_bootstrap(dbs, stat, n_boot=200) == (point, lo, hi)

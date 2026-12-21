"""PortableGate gives scikit-learn's probabilities for both kinds of gate, after a save and load."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sqlgate.decision.gate import DecisionGate
from sqlgate.decision.portable import PortableGate
from sqlgate.models.calibration import fit_calibrator, log_odds


@pytest.mark.parametrize("pipe", [
    Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(C=0.1))]),
    Pipeline([("clf", RandomForestClassifier(n_estimators=20, random_state=0))]),
])
def test_portable_gate_matches_scikit_learn(pipe, tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 4)) * [1, 10, 100, 0.1], columns=list("abcd"))
    y = (X.a + X.b / 10 + rng.normal(size=300) > 0).astype(int).to_numpy()
    pipe.fit(X, y)
    gate = DecisionGate(pipe, fit_calibrator(log_odds(pipe, X), y), list(X.columns), 0.8, None, {"run": "test"})
    PortableGate.from_gate(gate).save(tmp_path)
    loaded = PortableGate.load(tmp_path)
    assert loaded.kind == ("logistic_regression" if "scale" in pipe.named_steps else "random_forest")
    np.testing.assert_allclose(loaded.probability(X), gate.probability(X), rtol=0, atol=1e-9)
    assert (loaded.decide(X)[1] == gate.decide(X)[1]).all()


def test_other_classifiers_are_refused():
    from sklearn.naive_bayes import GaussianNB

    X, y = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]}), np.array([0, 0, 1, 1])
    pipe = Pipeline([("clf", GaussianNB())]).fit(X, y)
    gate = DecisionGate(pipe, fit_calibrator(log_odds(pipe, X), y), ["a"], 0.8, None, {})
    with pytest.raises(ValueError, match="random forest or a logistic regression"):
        PortableGate.from_gate(gate)

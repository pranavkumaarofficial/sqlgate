"""A fitted gate (random forest or logistic regression) stored as plain arrays instead of a pickle.

`gate.joblib` can only be loaded safely by someone who trusts the file, and reliably only with the same
scikit-learn version. The demo ships its gate as numbers (npz + json) and scores it here. The result is the
same as scikit-learn's: scripts/12_build_demo.py checks this before writing the files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sqlgate.decision.gate import DecisionGate, decide
from sqlgate.models.calibration import log_odds_from_log_proba, sigmoid


@dataclass
class PortableGate:
    """Same interface as DecisionGate, for a random forest or a logistic regression, with Platt calibration."""

    arrays: dict[str, np.ndarray]  # forest: feature, threshold, left, right, p1 (all trees joined), roots
                                   # logistic regression: mean, scale (the scaler), coef, intercept
    feature_columns: list[str]
    platt: tuple[float, float]     # slope, intercept
    serve_threshold: float
    abstain_below: float | None
    meta: dict[str, Any]
    kind: str = "random_forest"

    @classmethod
    def from_gate(cls, gate: DecisionGate) -> "PortableGate":
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        final = gate.model.steps[-1][1]
        lr = gate.calibrator.model
        common = (list(gate.feature_columns), (float(lr.coef_[0, 0]), float(lr.intercept_[0])),
                  float(gate.serve_threshold), gate.abstain_below, dict(gate.meta))
        if isinstance(final, LogisticRegression):
            steps = [s for _, s in gate.model.steps[:-1]]
            if len(steps) != 1 or not isinstance(steps[0], StandardScaler):
                raise ValueError("a logistic-regression gate must be StandardScaler -> LogisticRegression")
            sc = steps[0]
            arrays = {"mean": sc.mean_, "scale": sc.scale_, "coef": final.coef_[0], "intercept": final.intercept_}
            return cls({k: np.asarray(v, dtype=float) for k, v in arrays.items()}, *common, kind="logistic_regression")
        if not isinstance(final, RandomForestClassifier):
            raise ValueError(f"PortableGate supports a random forest or a logistic regression, not {type(final).__name__}")
        parts: dict[str, list[np.ndarray]] = {k: [] for k in ("feature", "threshold", "left", "right", "p1")}
        roots, offset = [], 0
        for est in gate.model.steps[-1][1].estimators_:
            t = est.tree_
            value = t.value[:, 0, :]
            roots.append(offset)
            parts["feature"].append(t.feature)
            parts["threshold"].append(t.threshold)
            parts["left"].append(np.where(t.children_left < 0, -1, t.children_left + offset))
            parts["right"].append(np.where(t.children_right < 0, -1, t.children_right + offset))
            parts["p1"].append(value[:, 1] / value.sum(axis=1))
            offset += t.node_count
        arrays = {k: np.concatenate(v) for k, v in parts.items()}
        arrays = {k: v.astype(np.int32) if k in ("feature", "left", "right") else v for k, v in arrays.items()}
        return cls({**arrays, "roots": np.array(roots, dtype=np.int32)}, *common)

    def _raw_probability(self, features: pd.DataFrame) -> np.ndarray:
        a = self.arrays
        if self.kind == "logistic_regression":
            X = features[self.feature_columns].to_numpy(dtype=float)
            z = ((X - a["mean"]) / a["scale"]) @ a["coef"] + a["intercept"][0]
            return 1.0 / (1.0 + np.exp(-z))  # scikit-learn's predict_proba for two classes
        X = features[self.feature_columns].to_numpy(dtype=np.float32)  # scikit-learn trees compare float32
        raw = np.empty(len(X))
        for i, x in enumerate(X):
            node = a["roots"].copy()
            while (inner := a["left"][node] >= 0).any():
                n = node[inner]
                node[inner] = np.where(x[a["feature"][n]] <= a["threshold"][n], a["left"][n], a["right"][n])
            raw[i] = a["p1"][node].mean()
        return raw

    def probability(self, features: pd.DataFrame) -> np.ndarray:
        raw = self._raw_probability(features)
        with np.errstate(divide="ignore"):
            log_p = np.log(np.column_stack([1 - raw, raw]))
        slope, intercept = self.platt
        return sigmoid(slope * log_odds_from_log_proba(log_p) + intercept)

    def decide(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        p = self.probability(features)
        return p, decide(p, self.serve_threshold, self.abstain_below)

    def save(self, folder: Path) -> None:
        np.savez_compressed(Path(folder) / "gate.npz", **self.arrays)
        info = {"kind": self.kind, "feature_columns": self.feature_columns, "platt": list(self.platt),
                "serve_threshold": self.serve_threshold, "abstain_below": self.abstain_below, "meta": self.meta}
        (Path(folder) / "gate.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, folder: Path) -> "PortableGate":
        info = json.loads((Path(folder) / "gate.json").read_text(encoding="utf-8"))
        with np.load(Path(folder) / "gate.npz", allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        return cls(arrays, info["feature_columns"], tuple(info["platt"]), info["serve_threshold"],
                   info["abstain_below"], info["meta"], info.get("kind", "random_forest"))

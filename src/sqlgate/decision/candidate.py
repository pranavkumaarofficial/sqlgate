"""Per-candidate gate helpers (Step 7b): pick each question's best-scored candidate."""

from __future__ import annotations

import numpy as np
import pandas as pd


def pick_best(q_ids: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Row positions of the highest-P candidate per question, ordered by question id.
    Ties go to the earlier row (rows are in sample order, so the lower sample index wins)."""
    d = pd.DataFrame({"q": q_ids, "p": p, "pos": np.arange(len(p))})
    return d.sort_values(["q", "p", "pos"], ascending=[True, False, True]).groupby("q")["pos"].first().to_numpy()

"""Agreement features: how much the 5 sampled queries agree on the result (and with the greedy query).

Built from the Step 3 `Selection` plus the execution records. Nothing here reads reference answers.
"""

from __future__ import annotations

import math
from typing import Any

from sqlgate.selection.selector import Selection


def _norm_sql(sql: str) -> str:
    return " ".join((sql or "").lower().split())


def agreement_features(
    sel: Selection,
    sample_sqls: list[str],
    greedy_exec: dict[str, Any] | None,
) -> dict[str, float]:
    n = len(sample_sqls)
    sizes = list(sel.group_sizes)
    second = sizes[1] if len(sizes) > 1 else 0
    total = sum(sizes)
    entropy = -sum((k / total) * math.log(k / total) for k in sizes) if total else 0.0
    greedy_hash = greedy_exec["result_hash"] if greedy_exec else None
    return {
        "agree_top": sel.agreement,
        "agree_share": sel.agreement / n if n else 0.0,
        "agree_second": second,
        "agree_margin": sel.agreement - second,
        "agree_n_groups": sel.n_groups,
        "agree_n_valid": sel.n_valid,
        "agree_entropy": entropy,
        "agree_tie": int(sel.tie),
        # The greedy (temperature-0) query is generated anyway (it is the E5 baseline), so it is
        # available at inference time.
        "greedy_ok": int(greedy_hash is not None),
        "greedy_agrees": int(greedy_hash is not None and greedy_hash == sel.result_hash),
        "sql_n_distinct": len({_norm_sql(s) for s in sample_sqls}),
    }

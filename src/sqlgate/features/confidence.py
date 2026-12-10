"""Model-confidence features from the saved token log-probabilities.

Scores are computed over the tokens of the SQL itself, not the surrounding ```sql fence, which the model
writes with near-certainty and would only dilute the averages. If the SQL can't be located in the reply
token by token, all tokens are used.

From the top-5 log-probabilities per step: the margin between the model's first and second choice, and
the entropy of the top-5 distribution (renormalised; an approximation of the full entropy).
"""

from __future__ import annotations

import math
from typing import Any


def sql_token_indices(sample: dict[str, Any]) -> list[int]:
    tokens, text, sql = sample.get("tokens") or [], sample.get("text") or "", sample.get("sql") or ""
    start = text.find(sql) if sql else -1
    if start < 0 or "".join(tokens) != text:
        return list(range(len(tokens)))
    end, pos, idx = start + len(sql), 0, []
    for i, t in enumerate(tokens):
        if pos < end and pos + len(t) > start:
            idx.append(i)
        pos += len(t)
    return idx or list(range(len(tokens)))


def _entropy(top: list[float]) -> float:
    ps = [math.exp(x) for x in top]
    z = sum(ps)
    return -sum((p / z) * math.log(p / z) for p in ps if p > 0) if z > 0 else 0.0


def sample_confidence(sample: dict[str, Any]) -> dict[str, float]:
    idx = sql_token_indices(sample)
    lps = [sample["logprobs"][i] for i in idx]
    ranks = [sample["ranks"][i] for i in idx]
    tops = [sample["top_logprobs"][i] for i in idx] if sample.get("top_logprobs") else []
    margins = [t[0] - t[1] for t in tops if len(t) > 1]
    entropies = [_entropy(t) for t in tops]
    if not lps:
        return {"mean_lp": -10.0, "min_lp": -10.0, "top1_share": 0.0, "mean_margin": 0.0, "min_margin": 0.0,
                "mean_entropy": 0.0, "max_entropy": 0.0, "n_tokens": 0}
    return {
        "mean_lp": sum(lps) / len(lps),
        "min_lp": min(lps),
        "top1_share": sum(r == 1 for r in ranks) / len(ranks),
        "mean_margin": sum(margins) / len(margins) if margins else 0.0,
        "min_margin": min(margins) if margins else 0.0,
        "mean_entropy": sum(entropies) / len(entropies) if entropies else 0.0,
        "max_entropy": max(entropies) if entropies else 0.0,
        "n_tokens": len(lps),
    }


def reference_index(samples: list[dict[str, Any]], served: int | None) -> int:
    """The sample whose SQL the features describe: the served one, else the most confident one."""
    if served is not None:
        return served
    return max(range(len(samples)), key=lambda i: (sample_confidence(samples[i])["mean_lp"], -i))


def confidence_features(
    samples: list[dict[str, Any]],
    greedy: dict[str, Any] | None,
    served: int | None,
) -> dict[str, float]:
    """`samples`: generation records of the sampled queries. When no sample produced a usable result
    (`served` is None), the served-sample features describe the most confident sample instead."""
    per = [sample_confidence(s) for s in samples]
    ref = reference_index(samples, served)
    s, raw = per[ref], samples[ref]
    f = {f"conf_served_{k}": v for k, v in s.items()}
    f["conf_served_log_tokens"] = math.log1p(f.pop("conf_served_n_tokens"))
    f["conf_served_cut_off"] = int(raw.get("finish_reason") == "length" or raw.get("extraction") != "code_block")
    f["conf_all_mean_lp"] = sum(p["mean_lp"] for p in per) / len(per)
    f["conf_all_min_lp"] = min(p["min_lp"] for p in per)
    f["conf_all_mean_entropy"] = sum(p["mean_entropy"] for p in per) / len(per)
    g = sample_confidence(greedy) if greedy else None
    f["conf_greedy_mean_lp"] = g["mean_lp"] if g else f["conf_all_mean_lp"]
    f["conf_greedy_min_lp"] = g["min_lp"] if g else f["conf_all_min_lp"]
    return f

"""Pick the served answer: the result most of the sampled queries agree on (Step 3).

Rules (settings `selection` in configs/default.yaml):
  - Only samples that ran and were not cut off at max_rows vote. An empty result is an answer like any
    other: judging it is the classifier's job, not the selector's.
  - The largest group of samples with the same result wins.
  - Tie between groups (`highest_mean_logprob`): the group whose most confident sample (highest mean
    token log-probability) is more confident wins. Remaining ties: the lower sample index.
  - Within the winning group, the most confident sample is the served query. All its members return
    the same result, so this choice never changes the answer, only which SQL is shown.

The greedy query does not vote: it is the separate single-query baseline.
Nothing here reads the reference answers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class Selection:
    served: int | None            # index of the served sample, None if no sample produced a usable result
    result_hash: str | None       # fingerprint of the served result
    agreement: int                # samples in the served group (0 if none)
    n_valid: int                  # samples that ran and were not cut off
    n_groups: int                 # distinct results among them
    group_sizes: tuple[int, ...]  # all group sizes, largest first
    tie: bool                     # the largest size was shared by more than one group


def mean_logprob(sample: dict[str, Any]) -> float:
    lps = sample.get("logprobs") or []
    return sum(lps) / len(lps) if lps else -math.inf


def select(
    samples: Sequence[dict[str, Any]],
    executions: Sequence[dict[str, Any]],
    tie_break: str = "highest_mean_logprob",
) -> Selection:
    """`samples`: generation records of the sampled queries; `executions`: their execution records, same order."""
    if len(samples) != len(executions):
        raise ValueError(f"{len(samples)} samples but {len(executions)} execution records")
    if tie_break != "highest_mean_logprob":
        raise ValueError(f"unknown tie_break {tie_break!r}")

    groups: dict[str, list[int]] = {}
    for i, ex in enumerate(executions):
        if ex["result_hash"] is not None:
            groups.setdefault(ex["result_hash"], []).append(i)
    if not groups:
        return Selection(None, None, 0, 0, 0, (), False)

    def best_member(members: list[int]) -> int:
        return max(members, key=lambda i: (mean_logprob(samples[i]), -i))

    def rank(item: tuple[str, list[int]]) -> tuple:
        members = item[1]
        b = best_member(members)
        return (len(members), mean_logprob(samples[b]), -b)

    winner_hash, members = max(groups.items(), key=rank)
    sizes = tuple(sorted((len(m) for m in groups.values()), reverse=True))
    return Selection(
        served=best_member(members),
        result_hash=winner_hash,
        agreement=len(members),
        n_valid=sum(sizes),
        n_groups=len(groups),
        group_sizes=sizes,
        tie=len(sizes) > 1 and sizes[0] == sizes[1],
    )

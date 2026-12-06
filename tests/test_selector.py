import math

import pytest

from sqlgate.labeling.labeler import label_hash
from sqlgate.selection.selector import mean_logprob, select


def S(*lps):
    return {"logprobs": list(lps)}


def E(h):
    return {"result_hash": h}


def test_clear_majority():
    s = select([S(-0.1)] * 5, [E("a"), E("a"), E("b"), E("a"), E(None)])
    assert (s.served, s.result_hash, s.agreement, s.n_valid, s.n_groups, s.group_sizes, s.tie) == (
        0, "a", 3, 4, 2, (3, 1), False)


def test_served_is_most_confident_member_of_winning_group():
    s = select([S(-0.5), S(-0.9), S(-0.1), S(-0.2), S(-0.3)], [E("a"), E("b"), E("b"), E("a"), E("a")])
    assert s.result_hash == "a" and s.served == 3  # -0.2 is the best of samples 0, 3, 4


def test_tie_goes_to_group_with_most_confident_sample():
    s = select([S(-0.5), S(-0.5), S(-0.1), S(-0.9), S(-2.0)], [E("a"), E("a"), E("b"), E("b"), E(None)])
    assert s.tie and s.result_hash == "b" and s.served == 2 and s.agreement == 2


def test_full_tie_goes_to_lower_index():
    s = select([S(-0.3)] * 5, [E("x"), E("y"), E("z"), E("w"), E("v")])
    assert s.tie and s.served == 0 and s.result_hash == "x" and s.agreement == 1 and s.n_groups == 5


def test_no_usable_sample():
    s = select([S(-0.1)] * 5, [E(None)] * 5)
    assert s.served is None and s.result_hash is None and s.agreement == 0 and s.n_valid == 0 and not s.tie


def test_empty_output_has_lowest_confidence():
    assert mean_logprob({"logprobs": []}) == -math.inf
    s = select([S(), S(-3.0)], [E("a"), E("b")])
    assert s.served == 1


def test_rejects_misaligned_inputs_and_unknown_tie_break():
    with pytest.raises(ValueError):
        select([S(-0.1)] * 5, [E("a")] * 4)
    with pytest.raises(ValueError):
        select([S(-0.1)], [E("a")], tie_break="first")


def test_label_hash():
    ref = {"ok": True, "result_hash": "a"}
    assert label_hash("a", ref) == 1 and label_hash("b", ref) == 0 and label_hash(None, ref) == 0
    assert label_hash(None, {"ok": False, "result_hash": None}) == 0

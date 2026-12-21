import numpy as np

from sqlgate.data.bird import Question
from sqlgate.features.build import feature_groups
from sqlgate.features.candidate import CANDIDATE_ID_COLUMNS, build_candidate_table, candidate_rows


def gen_sample(sql, lp=-0.1, fence_lp=-0.001):
    """A generation record whose reply is ```sql\n<sql>\n``` with the given log-probs (as in test_features)."""
    tokens = ["```", "sql", "\n", sql, "\n", "```"]
    lps = [fence_lp, fence_lp, fence_lp, lp, fence_lp, fence_lp]
    return {"sql": sql, "text": "".join(tokens), "tokens": tokens, "logprobs": lps, "ranks": [1] * 6,
            "top_logprobs": [[x, x - 2.0, x - 3.0, x - 4.0, x - 5.0] for x in lps],
            "finish_reason": "stop", "extraction": "code_block"}


def exe(h, ok=True, n_rows=1, n_cols=1, err=None):
    return {"ok": ok, "error_type": err, "n_rows": n_rows, "n_cols": n_cols, "truncated": False,
            "elapsed": 0.01, "result_hash": h if ok else None, "preview": [[234]]}


Q = Question(721, "superhero", "How many superheroes have blue eyes?", "colour = 'Blue'",
             gold_sql="SECRET GOLD", difficulty="simple")


def _question():
    sqls = ["SELECT 1", "SELECT 1 ", "SELECT 2", "SELECT bad", "SELECT 3"]
    gen = {"candidates": [gen_sample(s, lp=-0.1 * (i + 1)) for i, s in enumerate(sqls)],
           "greedy": gen_sample("SELECT 2")}
    execs = {"candidates": [exe("a"), exe("a"), exe("b"), exe(None, ok=False, err="no_such_column"), exe("c")],
             "greedy": exe("b")}
    return gen, execs


def test_one_row_per_candidate_with_a_result():
    gen, execs = _question()
    rows = candidate_rows(Q, gen, execs, "highest_mean_logprob")
    assert [r["candidate"] for r in rows] == [0, 1, 2, 4]  # the failed query has nothing to serve


def test_agreement_is_relative_to_the_candidate():
    gen, execs = _question()
    rows = {r["candidate"]: r for r in candidate_rows(Q, gen, execs, "highest_mean_logprob")}
    assert rows[0]["agree_cand_size"] == 2 and rows[0]["agree_cand_is_majority"] == 1
    assert rows[0]["agree_cand_rank"] == 1 and rows[0]["agree_cand_gap"] == 0
    assert rows[2]["agree_cand_size"] == 1 and rows[2]["agree_cand_is_majority"] == 0
    assert rows[2]["agree_cand_rank"] == 2 and rows[2]["agree_cand_gap"] == 1
    # greedy returned "b": it agrees with candidate 2, not with the majority
    assert rows[2]["greedy_agrees"] == 1 and rows[0]["greedy_agrees"] == 0
    # question-level columns are the same on every row
    assert len({r["agree_top"] for r in rows.values()}) == 1


def test_candidate_features_describe_that_candidate():
    gen, execs = _question()
    rows = {r["candidate"]: r for r in candidate_rows(Q, gen, execs, "highest_mean_logprob")}
    assert np.isclose(rows[0]["conf_served_mean_lp"], -0.1)
    assert np.isclose(rows[4]["conf_served_mean_lp"], -0.5)


def test_table_has_ids_and_every_feature_in_a_group():
    gen, execs = _question()
    df = build_candidate_table({721: Q}, {721: gen}, {721: execs}, {721: 3})
    assert list(df.columns[:4]) == CANDIDATE_ID_COLUMNS and len(df) == 4
    feats = [c for c in df.columns if c not in CANDIDATE_ID_COLUMNS]
    assert sum(len(v) for v in feature_groups(feats).values()) == len(feats)
    assert not df[feats].isna().any().any()


def test_pick_best_takes_highest_p_per_question_and_earlier_row_on_ties():
    from sqlgate.decision.candidate import pick_best

    q = np.array([7, 7, 7, 3, 3])
    p = np.array([0.2, 0.9, 0.9, 0.4, 0.1])
    assert list(pick_best(q, p)) == [3, 1]  # question 3 -> row 3; question 7 -> row 1 (tie with row 2)


def test_pooled_runs_add_the_source_model_and_cross_model_agreement():
    gen, execs = _question()
    single = candidate_rows(Q, gen, execs, "highest_mean_logprob")
    assert "conf_source_model" not in single[0]  # one-model runs are unchanged
    for i, s in enumerate(gen["candidates"]):
        s["source_model"] = 0 if i < 2 else 1  # "a" comes only from model 0; "b" and "c" only from model 1
    gen["candidates"][4] = {**gen["candidates"][4], "sql": "SELECT 1"}
    execs["candidates"][4] = exe("a")  # now model 1 also returns "a"
    rows = {r["candidate"]: r for r in candidate_rows(Q, gen, execs, "highest_mean_logprob")}
    assert rows[0]["conf_source_model"] == 0 and rows[4]["conf_source_model"] == 1
    assert rows[0]["agree_cand_n_models"] == 2 and rows[2]["agree_cand_n_models"] == 1
    assert "conf_source_model" in feature_groups([c for c in rows[0] if c != "candidate"])["confidence"]

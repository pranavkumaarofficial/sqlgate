import ast
from pathlib import Path

import pytest

from sqlgate.data.bird import Question
from sqlgate.features.agreement import agreement_features
from sqlgate.features.build import ID_COLUMNS, build_feature_table, feature_groups
from sqlgate.features.confidence import confidence_features, sample_confidence, sql_token_indices
from sqlgate.features.consistency import consistency_features
from sqlgate.features.execution import execution_features
from sqlgate.features.structure import structure_features
from sqlgate.selection.selector import select

FEATURES_DIR = Path(__file__).parents[1] / "src" / "sqlgate" / "features"


def gen_sample(sql, lp=-0.1, fence_lp=-0.001):
    """A generation record whose reply is ```sql\n<sql>\n``` with the given log-probs."""
    tokens = ["```", "sql", "\n", sql, "\n", "```"]
    lps = [fence_lp, fence_lp, fence_lp, lp, fence_lp, fence_lp]
    return {"sql": sql, "text": "".join(tokens), "tokens": tokens, "logprobs": lps, "ranks": [1] * 6,
            "top_logprobs": [[x, x - 2.0, x - 3.0, x - 4.0, x - 5.0] for x in lps],
            "finish_reason": "stop", "extraction": "code_block"}


def exe(h, ok=True, n_rows=1, n_cols=1, err=None, preview=((234,),)):
    return {"ok": ok, "error_type": err, "n_rows": n_rows, "n_cols": n_cols, "truncated": False,
            "elapsed": 0.01, "result_hash": h if ok else None, "preview": [list(r) for r in preview]}


def test_confidence_uses_sql_tokens_only():
    s = gen_sample("SELECT 1", lp=-0.5)
    assert sql_token_indices(s) == [3]
    c = sample_confidence(s)
    assert c["mean_lp"] == pytest.approx(-0.5) and c["mean_margin"] == pytest.approx(2.0)


def test_confidence_falls_back_to_all_tokens_when_unmatched():
    s = gen_sample("SELECT 1")
    s["sql"] = "SELECT 2"  # not in the text
    assert sql_token_indices(s) == list(range(6))


def test_confidence_without_served_uses_most_confident_sample():
    samples = [gen_sample("SELECT 1", lp=-2.0), gen_sample("SELECT 2", lp=-0.2)]
    f = confidence_features(samples, None, served=None)
    assert f["conf_served_mean_lp"] == pytest.approx(-0.2)
    assert f["conf_greedy_mean_lp"] == pytest.approx(f["conf_all_mean_lp"])


def test_execution_features():
    ex = [exe("a"), exe("a"), exe(None, ok=False, err="no_such_column"), exe("b", n_rows=0), exe(None, ok=False, err="timeout")]
    f = execution_features(ex, served=0)
    assert f["exec_success_rate"] == pytest.approx(0.6)
    assert (f["exec_n_schema_errors"], f["exec_n_timeouts"], f["exec_n_other_errors"]) == (1, 1, 0)
    assert f["exec_empty_rate"] == pytest.approx(1 / 3)
    assert f["served_single_value"] == 1 and f["served_empty"] == 0 and f["has_served"] == 1
    assert execution_features(ex, served=None)["has_served"] == 0


def test_agreement_features():
    samples = [gen_sample(s) for s in ["SELECT 1", "select  1", "SELECT 2", "SELECT 3", "SELECT 4"]]
    ex = [exe("a"), exe("a"), exe("a"), exe("b"), exe(None, ok=False, err="syntax")]
    sel = select(samples, ex)
    f = agreement_features(sel, [s["sql"] for s in samples], exe("a"))
    assert (f["agree_top"], f["agree_second"], f["agree_margin"], f["agree_n_groups"]) == (3, 1, 2, 2)
    assert f["greedy_agrees"] == 1 and f["sql_n_distinct"] == 4  # "SELECT 1" == "select  1" after normalising
    assert agreement_features(sel, [s["sql"] for s in samples], exe("b"))["greedy_agrees"] == 0


def test_structure_features():
    f = structure_features(
        "SELECT T2.colour, COUNT(*) / 12 FROM superhero AS T1 JOIN colour AS T2 ON T1.eye_colour_id = T2.id "
        "WHERE T2.colour = 'Blue' AND T1.id > 3 GROUP BY T2.colour ORDER BY 2 DESC LIMIT 1")
    assert f["sql_parse_ok"] == 1
    assert (f["sql_n_tables"], f["sql_n_joins"], f["sql_n_aggregates"], f["sql_n_select_cols"]) == (2, 1, 1, 2)
    assert f["sql_n_conditions"] == 2 and f["sql_has_group_by"] and f["sql_has_limit"]
    assert f["sql_int_division"] == 1
    assert structure_features("SELECT CAST(COUNT(*) AS REAL) / 12 FROM t")["sql_int_division"] == 0
    assert structure_features("SELECT COUNT(*) * 100.0 / 12 FROM t")["sql_int_division"] == 0
    assert structure_features("SELECT a FROM t WHERE b IN (SELECT c FROM u)")["sql_n_subqueries"] == 1
    assert structure_features("SELEC nonsense ((")["sql_parse_ok"] == 0


def test_consistency_features():
    f = consistency_features("How many superheroes have blue eyes?", "blue eyes refers to colour = 'Blue'",
                             "SELECT id FROM superhero WHERE colour = 'blue'")
    assert f["fit_asks_count"] == 1 and f["fit_count_missing"] == 1
    assert f["fit_ev_n_literals"] == 1 and f["fit_ev_literal_coverage"] == 0 and f["fit_ev_case_mismatch"] == 1
    g = consistency_features("Which hero is the tallest?", "", "SELECT name FROM h ORDER BY height DESC LIMIT 1")
    assert g["fit_ev_literal_coverage"] == 1.0 and g["fit_has_evidence"] == 0


def test_build_table_groups_and_ids():
    q = Question(721, "superhero", "How many superheroes have blue eyes?", "colour = 'Blue'",
                 gold_sql="SECRET GOLD", difficulty="simple")
    gen = {"candidates": [gen_sample("SELECT COUNT(*) FROM superhero WHERE colour = 'Blue'")] * 5,
           "greedy": gen_sample("SELECT COUNT(*) FROM superhero WHERE colour = 'Blue'")}
    ex = {"candidates": [exe("a")] * 5, "greedy": exe("a")}
    df = build_feature_table({721: q}, {721: gen}, {721: ex}, {721: 8})
    assert list(df.columns[:3]) == ID_COLUMNS and len(df) == 1
    assert df.loc[0, "agree_top"] == 5 and df.loc[0, "greedy_agrees"] == 1
    groups = feature_groups(list(df.columns))
    assert sorted(c for cols in groups.values() for c in cols) == sorted(c for c in df.columns if c not in ID_COLUMNS)
    assert "sql_n_distinct" in groups["agreement"]
    assert not any(df.astype(str).apply(lambda col: col.str.contains("SECRET GOLD")).any())


def test_feature_code_never_reads_labels_or_gold():
    """Leakage guard: no feature module may import the labeler or touch gold_sql / difficulty."""
    for path in FEATURES_DIR.glob("*.py"):
        src = path.read_text()
        tree = ast.parse(src)
        imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not any(m and "labeling" in m for m in imports), path.name
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not attrs & {"gold_sql", "difficulty"}, path.name

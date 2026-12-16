"""Check that the numbers in the report are the saved canonical results (Step 11).

    python scripts/11_check_report.py            # exits with status 1 on any mismatch; runs in CI
    python scripts/11_check_report.py --write    # also rewrites report/CLAIMS.md (claim -> source -> command)

Each claim is the exact text expected in report/sqlgate_report.tex, built here from the saved files. So a
number that changes in the results, or is edited by hand in the report, fails the check.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CANON, FACTS = ROOT / "results/canonical/full_v2", ROOT / "results/canonical/full_v2_facts"
REPORT = ROOT / "report/sqlgate_report.tex"
COMMANDS = {"classifiers": "07_train_classifiers.py", "gate": "07b_decision_gate.py", "candidate_selection": "07e_candidate_selection.py",
            "experiments": "08_run_experiments.py", "protocol_audit": "09_protocol_audit.py", "facts.json": "08b_report_facts.py --old-gold",
            "sensitivity.csv": "08c_run_to_run_sensitivity.py", "repair_prompts.json": "07c_repair.py prepare", "manifest.json": "10_canonical_run.py"}
STALE = ["29.3", "30.8", "9.7\\%", "32.1", "0.821", "1,062", "116 automated", "target is met", "closes 40", "0.462", "@"]


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}\\%"


def signed(x: float, d: int = 3) -> str:
    return f"{x:+.{d}f}"


def squeeze(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def build_claims() -> list[tuple[str, str, str]]:
    """(section, expected text, source file)"""
    out: list[tuple[str, str, str]] = []
    add = lambda sec, text, src: out.append((sec, text, src))  # noqa: E731
    js = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
    facts, desc = js(FACTS / "facts.json"), js(CANON / "experiments/descriptive.json")

    # ---- dataset, generation, execution
    f = "facts.json"
    for db, d in facts["per_db"].items():
        add("Table 2", f"{db.replace('_', chr(92) + '_')} & {d['n']} & {d['simple']} / {d['moderate']} / {d['challenging']}", f)
    t = facts["difficulty"]
    add("Table 2", f"\\textbf{{{facts['questions']:,}}} & \\textbf{{{t['simple']} / {t['moderate']} / {t['challenging']}}}", f)
    c = facts["cleaned_release"]
    add("3.1", f"fixed {c['changed_queries']} reference queries, and {c['different_answer']} of them", f)
    g = facts["gold"]
    add("3.3", f"We found {g['uses_current_time']} reference queries that use the current date or time", f)
    add("3.3", f"{pct(g['single_value'], 0)} of reference answers are a single value, and {pct(g['uses_join'], 0)} of reference queries use a join", f)
    if g["empty"] == 0:
        add("3.3", "No reference answer is empty", f)
    add("4.2", f"median {facts['prompt_tokens']['median']:,.0f} tokens, longest {facts['prompt_tokens']['max']:,}", f)
    add("4.2", f"{facts['generation']['minutes']:.0f} minutes for all 1,534 questions (9,204 queries)", f)
    nb = facts["naive_bayes"]
    add("4.7", f"exactly 0 or 1 for {pct(nb['share_probability_exactly_0_or_1'], 0)} of questions", f)
    add("4.7", f"lowered its ROC-AUC from {nb['auc_calibrated_on_log_odds']:.2f} to {nb['auc_calibrated_on_probabilities']:.2f}", f)
    a = facts["accuracy"]
    cols = ["all", "simple", "moderate", "challenging"]
    for label, k in [("Greedy query (temperature 0)", "greedy"), ("Majority vote of 5 samples (served)", "majority"),
                     ("Oracle: at least one of 5 correct", "oracle")]:
        add("Table 9", f"{label} & " + " & ".join(pct(a[x][k]) for x in cols), f)
    e = facts["execution"]
    add("6.1", f"Of the {e['queries']:,} queries, {pct(e['failed'] / e['queries'])} failed to run", f)
    er = e["errors"]
    add("6.1", f"({er['no_such_column']:,} of {e['failed']:,} failures), followed by ambiguous columns ({er['ambiguous_column']}), "
               f"syntax errors ({er['syntax']}), unknown functions ({er['function']}), unknown tables ({er['no_such_table']}) and "
               f"timeouts ({er['timeout']})", f)
    b = facts["by_agreement"]
    add("Figure 2", " ".join(f"({6 - int(k)},{100 * b[k]['accuracy']:.1f})".replace(",0.0)", ",0)") for k in "543210"), f)
    add("Figure 2", "{}, {}, {}, {}, {} and {}".format(*(b[k]["n"] for k in "543210")), f)
    add("6.1", f"All {facts['served_empty']['n']} questions whose served answer was empty are wrong", f)

    # ---- E1 and E3
    f = "classifiers/metrics.csv"
    m = pd.read_csv(CANON / f).set_index("model")
    names = {"baseline_agreement": "Baseline: agreement", "baseline_logprob": "Baseline: mean log-prob", "naive_bayes": "Naive Bayes",
             "logistic_regression": "Logistic regression", "decision_tree": "Decision tree", "random_forest": "Random forest", "mlp": "MLP"}
    for k, n in names.items():
        x = m.loc[k]
        err = "--" if x.coverage == 0 else pct(x.served_risk)
        add("Table 10", f"{n} & {x.roc_auc:.3f} & {x.pr_auc:.3f} & {x.brier:.3f} & {x.ece:.3f} & {x.aurc:.3f} & {pct(x.coverage)} & {err}", f)
    u = pd.read_csv(CANON / "experiments/uncertainty.csv").set_index("quantity")
    f = "experiments/uncertainty.csv"
    iv = lambda q, d=3, k=1: f"[{signed(k * u.loc[q, 'lo'], d)}, {signed(k * u.loc[q, 'hi'], d)}]"  # noqa: E731
    q = "ROC-AUC random_forest - baseline_agreement"
    add("6.2", f"${signed(u.loc[q, 'estimate'])}$ ROC-AUC for random forest, 95\\% interval ${iv(q)}$", f)
    q = "ROC-AUC random_forest - logistic_regression"
    add("6.2", f"The difference is ${signed(u.loc[q, 'estimate'])}$ ROC-AUC with a 95\\% interval of ${iv(q)}$", f)
    add("6.2", f"ahead on only {int(u.loc[q, 'n_db_higher'])} of 11 databases", f)
    base = u[u.index.str.contains(" - baseline_")]
    assert (base.n_db_higher == 11).all() and (base.lo > 0).all()
    add("6.2", "Each of the five classifiers has a higher ROC-AUC than each baseline on \\textbf{all 11} unseen databases", f)
    pf = pd.read_csv(CANON / "classifiers/per_fold.csv")
    sd = pf.groupby("model")["roc_auc"].std()
    add("6.3", f"is {sd['logistic_regression']:.3f} for logistic regression and {sd['random_forest']:.3f} for random forest", "classifiers/per_fold.csv")

    # ---- E4
    f = "gate/gate_metrics.csv"
    gm = pd.read_csv(CANON / f)
    db = pd.read_csv(CANON / "gate/per_db.csv")

    def gate_row(model, method, target):
        x = gm[(gm.model == model) & (gm.method == method) & (gm.target == target)].iloc[0]
        d = db[(db.model == model) & (db.method == method) & (db.target == target) & (db.coverage > 0)]
        return x, int((d.served_risk > target + 1e-9).sum()), len(d), d.served_risk.max()

    for label, model, method, target in [("SQLGate, empirical threshold", "auto", "empirical", 0.10), ("SQLGate, 95\\% upper-bound threshold", "auto", "ucb", 0.10),
                                         ("SQLGate, empirical threshold", "auto", "empirical", 0.05), ("SQLGate, empirical threshold", "auto", "empirical", 0.15),
                                         ("SQLGate, empirical threshold", "auto", "empirical", 0.20), ("Agreement alone", "baseline_agreement", "empirical", 0.20),
                                         ("Mean log-probability alone", "baseline_logprob", "empirical", 0.10)]:
        x, over, n, worst = gate_row(model, method, target)
        add("Table 11", f"{label} & {target:.0%} & {pct(x.coverage)} & {pct(x.served_risk)} & {over} / {n} (worst {pct(worst)})".replace("% &", "\\% &", 1)
            if "95" not in label else f"{label} & {100 * target:.0f}\\% & {pct(x.coverage)} & {pct(x.served_risk)} & {over} / {n} (worst {pct(worst)})", f)
    x, over, _, _ = gate_row("auto", "empirical", 0.10)
    n_served, n_wrong = int(x.served_correct + x.wrong_served), int(x.wrong_served)
    add("Abstract", f"\\textbf{{{pct(x.coverage)}}} of questions with \\textbf{{{pct(x.served_risk)}}} error", f)
    add("Abstract", f"error is above 10\\% on {over} of the 11 unseen databases", "gate/per_db.csv")
    add("6.4", f"the gate answers {n_served} of 1,534 questions ({pct(x.coverage)}), of which {n_wrong} are wrong ({pct(x.served_risk)})", f)
    cv, se = u.loc["gate: coverage"], u.loc["gate: served error"]
    add("6.4", f"{100 * cv.lo:.0f}--{100 * cv.hi:.0f}\\% for coverage and {100 * se.lo:.1f}--{100 * se.hi:.1f}\\% for served error", "experiments/uncertainty.csv")
    main = db[(db.model == "auto") & (db.method == "empirical") & (db.target == 0.10)]
    for _, r in main.iterrows():
        add("Table 12", f"{r.db_id.replace('_', chr(92) + '_')} & {int(r.n)} & {int(r.served_correct + r.wrong_served)} & {int(r.wrong_served)} & "
                        f"{pct(r.coverage)} & {pct(r.served_risk)}", "gate/per_db.csv")
    add("6.4", f"({main.threshold.min():.2f}--{main.threshold.max():.2f})", "gate/per_db.csv")
    pts = [gate_row("auto", "empirical", t)[0] for t in (0.05, 0.10, 0.15, 0.20)]
    add("Figure 3", " ".join(f"({100 * p.coverage:.1f},{100 * p.served_risk:.1f})" for p in pts) + " (100,46.4)", f)
    add("4.8", f"serving threshold of \\textbf{{{js(CANON / 'gate/gate.json')['serve_threshold']:.3f}}}", "gate/gate.json")
    w = pd.Series([v["model"] for v in js(CANON / "gate/folds.json").values()]).value_counts() if (CANON / "gate/folds.json").exists() else None
    summary = (CANON / "gate/summary.txt").read_text(encoding="utf-8")
    chosen = re.search(r"'random_forest': (\d+), 'logistic_regression': (\d+)", summary) if w is None else None
    add("6.4", f"(random forest won {chosen[1]} folds, logistic regression {chosen[2]})", "gate/summary.txt")

    # ---- E2 and descriptive checks
    f = "experiments/ablation.csv"
    ab = pd.read_csv(CANON / f).set_index("group")
    for k, n in {"execution": "Execution", "agreement": "Agreement", "confidence": "Confidence", "structure": "SQL structure",
                 "consistency": "Question--SQL fit"}.items():
        r = ab.loc[k]
        add("Table 13", f"{n} & {r.n_features} & {r.auc_only:.3f} & {r.auc_without:.3f} & ${signed(r['diff'])}$ "
                        f"$[{signed(r.database_lo)}, {signed(r.database_hi)}]$ & {r.n_db_lower} / 11", f)
    f = "experiments/descriptive.json"
    s = desc["single_feature_auc"]
    add("6.6", f"ROC-AUC {s['agree_margin']:.3f}), the votes for the served answer (\\fname{{agree_top}}, {s['agree_top']:.3f})", f)
    add("6.6", f"on the served query ({s['conf_served_mean_lp']:.3f}) and on the greedy query ({s['conf_greedy_mean_lp']:.3f})", f)
    add("6.6", f"whether the greedy query agrees with the majority ({s['greedy_agrees']:.3f})", f)
    add("6.6", f"({s['conf_served_mean_entropy']:.3f} as a positive score)", f)
    add("6.6", f"({s['sql_n_distinct']:.3f}), and the query length in tokens ({s['conf_served_log_tokens']:.3f})", f)
    h = desc["shape"]
    add("6.6", f"correct {pct(h['accuracy_1_column'], 0)} of the time; with four or more columns, only {pct(h['accuracy_4plus_columns'], 0)}", f)
    add("6.6", f"Of the {h['wrong_served']} wrong served answers, {h['wrong_different_n_columns']} have a different number of columns from the "
               f"reference, and {h['wrong_extra_columns']} of them have", f)
    d = desc["integer_division"]
    add("6.6", f"fires on {d['n']} questions, and only {pct(d['accuracy'])} of those are correct", f)
    k = desc["checks"]
    add("6.8", f"ROC-AUC of {min(k['shuffled_labels_auc']):.2f}--{max(k['shuffled_labels_auc']):.2f} over five shuffles", f)
    add("6.8", f"On the {k['nonempty_n']:,} questions with a non-empty served answer, logistic regression still scores "
               f"{k['nonempty_auc']:.2f} (agreement alone: {k['nonempty_auc_agreement']:.2f})", f)
    add("6.8", f"still separates right from wrong with a ROC-AUC of {k['unanimous_auc']:.2f}", f)
    add("7", f"Among unanimous answers, the classifier still reaches a ROC-AUC of {k['unanimous_auc']:.2f}", f)

    # ---- E6
    f = "candidate_selection/metrics.csv"
    cs = pd.read_csv(CANON / f).set_index("model")
    lr, rf = cs.loc["logistic_regression"], cs.loc["random_forest"]
    acc = [100 * a["all"]["greedy"], 100 * a["all"]["majority"], 100 * rf.selection_accuracy, 100 * lr.selection_accuracy, 100 * a["all"]["oracle"]]
    add("Figure 4", " ".join(f"({v:.1f},{i})" for i, v in enumerate(acc, 1)), f)
    add("Abstract", f"accuracy from {pct(a['all']['majority'])} (majority vote) to {acc[2]:.1f}--{acc[3]:.1f}\\%", f)
    for mod, lab in [("logistic_regression", "logistic regression"), ("random_forest", "random forest")]:
        d = pf[(pf.model == mod) & (pf.coverage > 0)]
        add("Table 14", f"Majority vote + gate, {lab} & {pct(m.loc[mod, 'coverage'])} & {pct(m.loc[mod, 'served_risk'])} & "
                        f"{int((d.served_risk > 0.10 + 1e-9).sum())} / {len(d)}", "classifiers/per_fold.csv")
        pa = pd.read_csv(CANON / "protocol_audit/per_db.csv")
        d = pa[(pa.gate == f"E6: {mod} picks + gate") & (pa.served > 0)]
        add("Table 14", f"Classifier picks + gate, {lab} & {pct(cs.loc[mod, 'coverage'])} & {pct(cs.loc[mod, 'served_error'])} & "
                        f"{int(d.over_target.sum())} / {len(d)}", "protocol_audit/per_db.csv")
    f = "experiments/uncertainty.csv"
    for mod in ("logistic_regression", "random_forest"):
        q = f"accuracy: {mod} picks - majority vote"
        add("6.7", f"${signed(100 * u.loc[q, 'estimate'], 1)}$ points", f)
        add("6.7", f"${iv(q, 1, 100)}$, better on " + (f"{int(u.loc[q, 'n_db_higher'])} of 11" if u.loc[q, "n_db_higher"] < 11 else "all 11"), f)
        q = f"coverage: {mod} picks + gate - majority vote + gate"
        add("6.7", f"${signed(100 * u.loc[q, 'estimate'], 1)}$", f)
        add("6.7", f"${iv(q, 1, 100)}$", f)
    add("6.7", f"is {cs.loc['logistic_regression', 'candidate_roc_auc']:.3f} (logistic regression) and "
               f"{cs.loc['random_forest', 'candidate_roc_auc']:.3f} (random forest)", "candidate_selection/metrics.csv")
    s6 = (CANON / "candidate_selection/summary.txt").read_text(encoding="utf-8")
    mv = {x[0]: x[1:] for x in re.findall(r"(\w+)\s+(\d+) questions: wrong->right (\d+), right->wrong (\d+)", s6)}
    a1, a2 = mv["logistic_regression"], mv["random_forest"]
    add("6.7", f"{a1[0]} questions ({a1[1]} wrong to right, {a1[2]} right to wrong), random forest on {a2[0]} ({a2[1]} and {a2[2]})",
        "candidate_selection/summary.txt")

    # ---- protocol audit
    audit = js(CANON / "protocol_audit/audit.json")
    bad = [k for k, v in audit.items() if v["status"] != "pass"]
    assert not bad, f"protocol audit not fully passed: {bad}"
    add("6.8", "Flipping every label of a test database changes none of its predictions", "protocol_audit/audit.json")
    add("6.8", "replaced by junk gives exactly the same tables and prompts", "protocol_audit/audit.json")
    add("6.8", "No question has candidates on both sides of any of the 11 outer or 110 inner splits", "protocol_audit/audit.json")

    # ---- E5 inputs
    dec = pd.read_csv(CANON / "gate/decisions.csv")
    rep = dec[dec.decision == "repair"]
    f = "gate/decisions.csv"
    groups = [("trusted enough", rep.label == 1), ("another sample was right", (rep.label == 0) & (rep.any_label == 1)),
              ("no sample was right", rep.any_label == 0)]
    add("6.9", f"holds back {len(rep):,} questions ({pct(len(rep) / len(dec), 0)})", f)
    for lab, mask in groups:
        add("Table 15", f"{lab} & {int(mask.sum())} & {pct(mask.mean(), 0)}", f)
    r = js(FACTS / "repair_prompts.json")
    add("6.9", f"all {r['prompts']:,} questions have been prepared (median {r['median_tokens']:,} tokens", "repair_prompts.json")

    # ---- run-to-run variation
    sv = pd.read_csv(FACTS / "sensitivity.csv")
    n = sv[sv.change == "timing noise"]
    add("6.5", f"coverage between {100 * n.coverage.min():.1f}\\% and {100 * n.coverage.max():.1f}\\% and served error between "
               f"{100 * n.served_error.min():.1f}\\% and {100 * n.served_error.max():.1f}\\%", "sensitivity.csv")
    n = sv[sv.change == "seed"]
    add("6.5", f"{100 * n.coverage.min():.1f}--{100 * n.coverage.max():.1f}\\% coverage at {100 * n.served_error.min():.1f}--"
               f"{100 * n.served_error.max():.1f}\\% error", "sensitivity.csv")
    n = sv[sv.change == "no timing"].iloc[0]
    add("6.5", f"{pct(n.coverage)} coverage at {pct(n.served_error)} error", "sensitivity.csv")
    return out


def test_count() -> int:
    """Tests collected by pytest (parametrised cases count separately), without running them."""
    import subprocess

    o = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT, capture_output=True, text=True).stdout
    return int(re.search(r"(\d+) tests? collected", o)[1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    raw = REPORT.read_text(encoding="utf-8")
    tex = squeeze(raw)
    plain = squeeze(re.sub(r"\\(?:textbf|texttt)\{((?:[^{}]|\\[{}])*)\}", r"\1", raw))  # tables with bold cells
    claims = build_claims()
    n = test_count()
    claims.append(("5.4", f"The codebase has {n} automated tests", "tests/ (pytest --collect-only)"))
    missing = [c for c in claims if squeeze(c[1]) not in tex and squeeze(c[1]) not in plain]
    for sec, text, src in missing:
        print(f"NOT IN REPORT  {sec}: {text}   [{src}]")
    body = re.sub(r"(?m)(?<!\\)%.*$", "", raw)
    stale = [s for s in STALE if s in body]
    for s in stale:
        print(f"STALE TEXT     {s}")
    print(f"{len(claims) - len(missing)} of {len(claims)} claims match the saved results; {len(stale)} stale strings")
    if args.write and not missing:
        rows = ["# Report claims and their sources", "",
                "Generated by `python scripts/11_check_report.py --write`. Files are under `results/canonical/full_v2/` (experiments) and",
                "`results/canonical/full_v2_facts/` (facts, sensitivity, repair prompts). Section numbers follow the report.", "",
                "| Section | Text in the report (LaTeX) | Source file | Command |", "|---|---|---|---|"]
        for sec, text, src in claims:
            cmd = next((f"`scripts/{c}`" for k, c in COMMANDS.items() if src.startswith(k)), "`python -m pytest`")
            rows.append(f"| {sec} | `{text.replace('|', chr(92) + '|')}` | `{src}` | {cmd} |")
        (ROOT / "report/CLAIMS.md").write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
        print("Wrote report/CLAIMS.md")
    return 1 if missing or stale else 0


if __name__ == "__main__":
    sys.exit(main())

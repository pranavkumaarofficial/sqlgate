"""Command line: `sqlgate demo` answers a question end to end, with no GPU and no download."""

from __future__ import annotations

import argparse
import json
import random
import sys

from sqlgate.pipeline import Answer

DEFAULT_QUESTION = 721
MAX_ROWS_SHOWN = 10


def _cell(v: object) -> str:
    s = "NULL" if v is None else str(v)
    return s if len(s) <= 40 else s[:37] + "..."


def _table(columns: list[str], rows: list[tuple], total: int) -> list[str]:
    shown = [[_cell(v) for v in r] for r in rows[:MAX_ROWS_SHOWN]]
    heads = [_cell(c) for c in columns]
    widths = [max(len(x) for x in col) for col in zip(heads, *shown)]
    line = lambda r: "  " + " | ".join(x.ljust(w) for x, w in zip(r, widths)).rstrip()  # noqa: E731
    out = [line(heads), "  " + "-+-".join("-" * w for w in widths), *(line(r) for r in shown)]
    if total == 0:
        out.append("  (no rows)")
    elif total > len(shown):
        out.append(f"  ... {total} rows in total")
    return out


def render(a: Answer, label: int | None = None, sources: list[str] | None = None) -> str:
    """`sources`: the model that wrote each query, shown when the queries come from several models."""
    out = [f"Question    {a.question}", "", "What happened"]
    n = len(a.candidates)
    for i, c in enumerate(a.candidates):
        by = f" ({sources[i]})" if sources else ""
        if not c["ok"]:
            what = f"failed ({c['error_type']})"
        else:
            what = f"{c['n_rows']} row{'s' if c['n_rows'] != 1 else ''}"
            if c["result_hash"] is not None and c["result_hash"] == a.selection.result_hash:
                what += "  <- majority answer"
        out.append(f"  query {i + 1} of {n}{by}: {what}")
    if a.sql is None:
        out += ["  No query gave a usable result."]
    else:
        out += [f"  {a.selection.agreement} of {n} queries agree on the answer.", "", "Selected SQL",
                *("  " + line for line in a.sql.strip().splitlines())]
    out += ["", f"Confidence  {a.confidence:.0%} that this answer is correct (shown to the user from {a.threshold:.0%})"]
    if a.served:
        out += ["Decision    SERVE", "", "Answer", *_table(a.result.columns, a.result.rows, a.result.n_rows)]
    else:
        out += ["Decision    ABSTAIN: the answer is withheld"]
    if label is not None:
        verdict = "correct" if label else "wrong"
        out += ["", f"Check       Compared with the benchmark's reference answer, the selected answer is {verdict}."]
        if a.served and not label:
            out += ["            SQLGate was confident and wrong here. The gate lowers this risk; it does not remove it."]
        elif not a.served and label:
            out += ["            SQLGate was too careful here: it withheld a correct answer."]
    return "\n".join(out)


def _as_json(a: Answer) -> dict:
    return {"question": a.question, "decision": "serve" if a.served else "abstain", "confidence": a.confidence,
            "threshold": a.threshold, "sql": a.sql, "agreement": a.selection.agreement,
            "n_candidates": len(a.candidates),
            "columns": a.result.columns if a.served else None,
            "rows": [list(r) for r in a.result.rows] if a.served else None}


def _demo(args: argparse.Namespace) -> int:
    from sqlgate import demo

    qs = demo.questions()
    meta = demo.gate().meta
    models = meta.get("language_models", ["Qwen2.5-Coder-7B-Instruct-AWQ"])
    if args.list:
        for qid, q in qs.items():
            print(f"{qid}  {q['question']}")
        return 0
    if args.all:
        answers = {qid: demo.replay(qid) for qid in qs}
        served = [qid for qid, a in answers.items() if a.served]
        wrong = sum(1 - demo.labels()[qid] for qid in served)
        always = sum(1 - v for v in demo.labels().values())
        print(f"{len(qs)} questions on the superhero database, which the gate was not trained on")
        print(f"  without the gate: {len(qs)} answered, {always} wrong ({always / len(qs):.1%})")
        print(f"  with the gate:    {len(served)} answered, {wrong} wrong ({wrong / len(served) + 1e-9:.1%})")
        overall = meta.get("all_databases")
        if overall:
            print(f"This is the easiest of the 11 databases. Over all 11, the gate answers {overall['coverage']:.1%} "
                  f"with {overall['served_error']:.1%} wrong.")
        return 0
    qid = random.choice(list(qs)) if args.random else args.question
    if qid not in qs:
        print(f"No saved question {qid}. Run `sqlgate demo --list` to see them ({min(qs)} to {max(qs)}).",
              file=sys.stderr)
        return 2
    a = demo.replay(qid)
    if args.json:
        print(json.dumps(_as_json(a), indent=2, ensure_ascii=False))
        return 0
    print(f"SQLGate demo, question {qid} (saved queries from {' + '.join(models)}, run now on a bundled database)\n")
    sources = ([models[s.get("source_model", 0)] for s in qs[qid]["generation"]["candidates"]]
               if len(models) > 1 else None)
    print(render(a, demo.labels()[qid], sources))
    print("\nTry: sqlgate demo --random | --list | --all")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # names with accents must not crash an old Windows console
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(prog="sqlgate", description="Knowing when to trust a local text-to-SQL model.")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo", help="answer a saved question end to end (no GPU, no download)")
    which = d.add_mutually_exclusive_group()
    which.add_argument("question", nargs="?", type=int, default=DEFAULT_QUESTION, help="question number")
    which.add_argument("--random", action="store_true", help="a random question")
    which.add_argument("--list", action="store_true", help="list the saved questions")
    which.add_argument("--all", action="store_true", help="run every question and count wrong answers")
    d.add_argument("--json", action="store_true", help="machine-readable output for one question")
    d.set_defaults(run=_demo)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())

"""Execute the generated queries, select the served answer, and label it (Step 3).

    python scripts/05_execute_and_label.py                    # run full_v2 (default)
    python scripts/05_execute_and_label.py --run pilot100 --workers 4

Reads   data/generations/<run>/candidates.jsonl, data/reference/gold_results.jsonl, data/splits/folds.csv
Writes  data/executions/<run>/
          executions.jsonl  what every query did (no reference answers involved). Resumable.
          selection.csv     one row per question: served sample, agreement (no reference answers involved)
          labels.csv        one row per question: is the served / greedy / any sample correct
          summary.txt       the report printed at the end

selection.csv and labels.csv are separate on purpose: features are built from the first, and the
labels are joined only for training and evaluation.
"""

from __future__ import annotations

import argparse
import collections
import csv
import io
import sys
from pathlib import Path

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.data.splits import load_folds
from sqlgate.execution.runner import execute_run, read_executions
from sqlgate.generation.generator import read_generations
from sqlgate.labeling.labeler import label_hash, load_reference_results
from sqlgate.selection.selector import select


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pct(k: int, n: int) -> str:
    return f"{k / n:6.1%}" if n else "     -"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--run", default="full_v2", help="generation run name under paths.generations")
    parser.add_argument("--workers", type=int, default=None, help="default: execution.workers")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ex_cfg = cfg["execution"]
    ds = BirdDataset.from_config(cfg)
    gens = read_generations(cfg["paths"]["generations"] / args.run / "candidates.jsonl")
    out_dir = cfg["paths"]["executions"] / args.run
    refs = load_reference_results(cfg["paths"]["reference"] / "gold_results.jsonl")
    folds = load_folds(cfg["paths"]["splits"] / "folds.csv")
    questions = {q.question_id: q for q in ds.questions()}

    failed_refs = sorted(q for q in gens if not refs[q]["ok"])
    if failed_refs:
        sys.exit(f"Reference answers missing for {failed_refs}: re-run scripts/02_reference_results.py "
                 "(raise execution.gold_timeout_seconds on a slow machine)")

    # 1. Execute (no reference answers involved)
    exec_path = execute_run(gens, ds.db_path, out_dir / "executions.jsonl", timeout=ex_cfg["timeout_seconds"],
                            max_rows=ex_cfg["max_rows"], workers=args.workers or ex_cfg["workers"],
                            log=lambda m: print(m, flush=True))
    execs = read_executions(exec_path)
    missing = set(gens) - set(execs)
    if missing:
        sys.exit(f"{len(missing)} questions have no execution record, e.g. {sorted(missing)[:5]}")

    # 2. Select (no reference answers involved) and 3. label
    sel_rows, label_rows = [], []
    for qid in sorted(gens):
        g, e = gens[qid], execs[qid]
        s = select(g["candidates"], e["candidates"], tie_break=cfg["selection"]["tie_break"])
        sel_rows.append({
            "question_id": qid, "db_id": g["db_id"], "fold": folds[qid],
            "served_index": "" if s.served is None else s.served,
            "served_hash": s.result_hash or "",
            "agreement": s.agreement, "n_valid": s.n_valid, "n_groups": s.n_groups,
            "group_sizes": "-".join(map(str, s.group_sizes)), "tie": int(s.tie),
            "served_empty": int(s.served is not None and e["candidates"][s.served]["n_rows"] == 0),
        })
        ref = refs[qid]
        sample_correct = [label_hash(c["result_hash"], ref) for c in e["candidates"]]
        label_rows.append({
            "question_id": qid,
            "label": label_hash(s.result_hash, ref),
            "greedy_label": label_hash(e["greedy"]["result_hash"], ref) if e.get("greedy") else "",
            "any_label": int(any(sample_correct)),
            "n_correct_samples": sum(sample_correct),
        })
    write_csv(out_dir / "selection.csv", sel_rows)
    write_csv(out_dir / "labels.csv", label_rows)

    # 4. Report
    out = io.StringIO()
    p = lambda *a: print(*a, file=out)  # noqa: E731
    n = len(sel_rows)
    lab = {r["question_id"]: r for r in label_rows}
    sel = {r["question_id"]: r for r in sel_rows}
    p(f"Run {args.run}: {n} questions, outputs in {out_dir}")

    slots = [x for r in execs.values() for x in ([r["greedy"]] if r.get("greedy") else []) + r["candidates"]]
    ran = sum(x["same_sql_as"] is None for x in slots)
    errors = collections.Counter(x["error_type"] for x in slots if not x["ok"])
    p(f"\nQueries: {len(slots)} ({ran} distinct per question were run, the rest were identical SQL)")
    p(f"Failed: {sum(errors.values())} ({pct(sum(errors.values()), len(slots)).strip()})  {dict(errors.most_common())}")
    p(f"Cut off at max_rows: {sum(x['truncated'] for x in slots)}   Empty results: {sum(x['ok'] and x['n_rows'] == 0 for x in slots)}")

    acc = lambda key, ids: sum(int(lab[i][key]) for i in ids)  # noqa: E731
    ids = sorted(lab)
    p(f"\nAccuracy over {n} questions:")
    p(f"  greedy (1 query, temperature 0)  {pct(acc('greedy_label', ids), n)}")
    p(f"  majority of 5 (served answer)    {pct(acc('label', ids), n)}")
    p(f"  any of 5 correct (oracle)        {pct(acc('any_label', ids), n)}")
    p(f"  ties broken by log-prob: {sum(r['tie'] for r in sel_rows)}   no usable sample: {sum(r['n_valid'] == 0 for r in sel_rows)}   "
      f"served an empty result: {sum(r['served_empty'] for r in sel_rows)} ({pct(sum(lab[i]['label'] for i in ids if sel[i]['served_empty']), sum(r['served_empty'] for r in sel_rows)).strip()} correct)")

    p("\nServed-answer accuracy by agreement (samples in the served group):")
    by_agree = collections.defaultdict(list)
    for i in ids:
        by_agree[sel[i]["agreement"]].append(lab[i]["label"])
    for k in sorted(by_agree, reverse=True):
        v = by_agree[k]
        p(f"  {k}/5  n={len(v):5d}  correct {pct(sum(v), len(v))}")

    p("\nBy difficulty (analysis only, never a feature):    n   greedy  majority  any-of-5")
    for d in ["simple", "moderate", "challenging"]:
        di = [i for i in ids if questions[i].difficulty == d]
        p(f"  {d:12s} {len(di):37d}  {pct(acc('greedy_label', di), len(di))}  {pct(acc('label', di), len(di))}  {pct(acc('any_label', di), len(di))}")

    p("\nBy database (= test fold):                         n   greedy  majority  any-of-5")
    for db in sorted({r["db_id"] for r in sel_rows}):
        di = [i for i in ids if sel[i]["db_id"] == db]
        p(f"  {folds[di[0]]:2d} {db:26s} {len(di):21d}  {pct(acc('greedy_label', di), len(di))}  {pct(acc('label', di), len(di))}  {pct(acc('any_label', di), len(di))}")

    report = out.getvalue()
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    return 0


if __name__ == "__main__":
    sys.exit(main())

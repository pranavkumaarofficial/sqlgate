"""Run every reference (gold) query once and save its result fingerprint.

Output: data/reference/gold_results.jsonl, one JSON record per question. Later steps compare
against these fingerprints instead of re-running the reference queries (three take 33-161 s).

    python scripts/02_reference_results.py               # 4 parallel workers
    python scripts/02_reference_results.py --workers 8
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.execution.executor import execute
from sqlgate.labeling.labeler import reference_record


def _run(args: tuple) -> dict:
    qid, db_id, db_path, sql, timeout, max_rows = args
    res = execute(db_path, sql, timeout=timeout, max_rows=max_rows)
    return reference_record(qid, db_id, res)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds = BirdDataset.from_config(cfg)
    ex = cfg["execution"]
    out_path = cfg["paths"]["reference"] / "gold_results.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    questions = ds.questions(cfg["data"]["max_questions"])
    jobs = [
        (q.question_id, q.db_id, ds.db_path(q.db_id), q.gold_sql, ex["gold_timeout_seconds"], ex["max_rows"])
        for q in questions
    ]
    print(f"Running {len(jobs)} reference queries with {args.workers} workers ...")

    start = time.time()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run, j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            records.append(fut.result())
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done ({time.time() - start:.0f}s)")

    records.sort(key=lambda r: r["question_id"])
    tmp = out_path.with_suffix(".jsonl.part")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(out_path)

    failed = [r for r in records if not r["ok"]]
    slow = sorted(((r["elapsed"], r["question_id"]) for r in records), reverse=True)[:3]
    print(f"\nSaved {len(records)} records to {out_path}")
    print(f"Succeeded: {len(records) - len(failed)}   Failed: {len(failed)}")
    print(f"Slowest: " + ", ".join(f"Q{q} {t:.0f}s" for t, q in slow))
    print(f"Empty results: {sum(r['n_rows'] == 0 for r in records if r['ok'])}")
    shapes = collections.Counter("1 value" if (r["n_rows"], r["n_cols"]) == (1, 1) else "other" for r in records)
    print(f"Single-value answers: {shapes['1 value']}")
    print(f"Wall time: {(time.time() - start) / 60:.1f} min")
    if failed:
        sys.exit("Some reference queries failed: " + ", ".join(f"Q{r['question_id']}: {r['error']}" for r in failed))


if __name__ == "__main__":
    main()

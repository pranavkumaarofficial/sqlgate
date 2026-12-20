"""Run Steps 3-6 for one generation run, the same way as for the course model (model comparison).

    python scripts/13_model_pipeline.py --run qwen38_27b --stage execute   # 05 execute + label, 06 + 06b features
    python scripts/13_model_pipeline.py --run qwen38_27b --stage train     # 07 classifiers, 07b gate
    python scripts/13_model_pipeline.py --run qwen38_27b --stage extra     # 07e candidate selection (E6)

Waits until the generation run is complete, skips steps whose outputs already exist, and logs each command
with its run time to results/models/<run>/pipeline.log. Settings are those of configs/default.yaml, unchanged.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from sqlgate.config import PROJECT_ROOT, load_config

STAGES = {
    "execute": [("05_execute_and_label.py", "executions", "labels.csv"),
                ("06_extract_features.py", "features", "features.csv"),
                ("06b_candidate_features.py", "features", "candidate_features.csv")],
    "train": [("07_train_classifiers.py", "results/classifiers", "platt/metrics.csv"),
              ("07b_decision_gate.py", "results/gate", "decisions.csv")],
    # second pass, after every model has E1 and E4
    "extra": [("07e_candidate_selection.py", "results/candidate_selection", "metrics.csv")],
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", choices=list(STAGES), required=True)
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config()
    gen = cfg["paths"]["generations"] / args.run / "candidates.jsonl"
    n_questions = 1534
    while not gen.exists() or sum(1 for _ in open(gen, encoding="utf-8")) < n_questions:
        time.sleep(30)  # the generation run writes candidates.jsonl only when it is complete
    if args.stage == "train":
        need = cfg["paths"]["features"] / args.run / "candidate_features.csv"
        while not need.exists():
            time.sleep(30)
    log = PROJECT_ROOT / "results/models" / args.run / "pipeline.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    for script, where, done_file in STAGES[args.stage]:
        root = PROJECT_ROOT / where if where.startswith("results") else cfg["paths"][where]
        if (root / args.run / done_file).exists():
            continue
        lock = log.parent / f"{script}.lock"
        if lock.exists():  # another process runs this step: wait for it instead of running it twice
            while not (root / args.run / done_file).exists() and lock.exists():
                time.sleep(30)
            if (root / args.run / done_file).exists():
                continue
        lock.touch()
        cmd = [sys.executable, f"scripts/{script}", "--run", args.run]
        if script.startswith(("07_", "07b_")):
            cmd += ["--n-jobs", str(args.n_jobs)]
        t0 = time.time()
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')}  $ {' '.join(cmd[1:])}\n")
            f.flush()
            code = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
            f.write(f"  exit {code} after {time.time() - t0:.0f} s\n")
        lock.unlink(missing_ok=True)
        if code:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())

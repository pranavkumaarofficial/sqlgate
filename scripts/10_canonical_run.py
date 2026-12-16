"""One canonical run of E1-E4 and E6: every number in the report comes from its saved outputs (Step 10).

    python scripts/10_canonical_run.py               # ~25 min on a laptop, no GPU
    python scripts/10_canonical_run.py --verify results/canonical/full_v2   # rerun and compare, change nothing there

1. checks the input files against configs/canonical_inputs.json (published data releases);
2. runs 07, 07b, 07e, 08 and 09 from a clean results folder;
3. copies their outputs to results/canonical/<run>/ with manifest.json: commit, versions, seed,
   commands, input and output checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from sqlgate.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config

PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "joblib", "threadpoolctl", "sqlglot", "PyYAML"]
STEPS = [["07_train_classifiers.py"], ["07b_decision_gate.py"],
         ["07e_candidate_selection.py", "--models", "logistic_regression", "random_forest", "--gate-model", "random_forest"],
         ["08_run_experiments.py"], ["09_protocol_audit.py"]]
OUTPUTS = {"classifiers": "platt", "gate": ".", "candidate_selection": ".", "experiments": ".", "protocol_audit": "."}
SKIP = {"gate.joblib"}             # binary; rebuilt by 07b
NOT_COMPARED = {"seconds"}         # run times


def sha256(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix in {".txt", ".csv", ".json", ".yaml"}:
        data = data.replace(b"\r\n", b"\n")  # same checksum on Windows and Linux
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def compare(new: Path, old: Path) -> list[str]:
    """Differences between two result folders: numbers within 1e-6, text exactly."""
    diffs = []
    for f in sorted(old.rglob("*.csv")):
        a, b = pd.read_csv(new / f.relative_to(old)), pd.read_csv(f)
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            diffs.append(f"{f.relative_to(old)}: shape differs")
            continue
        for c in a.columns:
            if c in NOT_COMPARED:
                continue
            num = pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]) and a[c].dtype != bool
            same = np.allclose(a[c], b[c], atol=1e-6, rtol=0, equal_nan=True) if num else a[c].astype(str).equals(b[c].astype(str))
            if not same:
                diffs.append(f"{f.relative_to(old)}: column {c}"
                             + (f" (largest difference {np.nanmax(np.abs(a[c] - b[c])):.2g})" if num else ""))
    return diffs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="full_v2")
    parser.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes (recorded in the manifest)")
    parser.add_argument("--verify", type=Path, default=None, help="compare with this saved canonical folder instead of writing one")
    args = parser.parse_args()
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    if dirty and not args.allow_dirty and not args.verify:
        sys.exit("uncommitted changes: commit first, so the manifest names the exact code")

    expected = json.loads((PROJECT_ROOT / "configs" / "canonical_inputs.json").read_text())
    actual = {f: sha256(PROJECT_ROOT / f) if (PROJECT_ROOT / f).exists() else "missing" for f in expected["files"]}
    wrong = [f for f in actual if actual[f] != expected["files"][f]]
    if wrong:
        sys.exit("inputs differ from the published releases (see configs/canonical_inputs.json): " + ", ".join(wrong))
    print(f"{len(actual)} input files match the releases", flush=True)

    cfg = load_config()
    res = cfg["paths"]["results"]
    for d in OUTPUTS:
        shutil.rmtree(res / d / args.run, ignore_errors=True)
    commands = []
    for step in STEPS:
        cmd = ["python", f"scripts/{step[0]}", "--run", args.run, *step[1:]]
        print("$ " + " ".join(cmd), flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, *cmd[1:]], cwd=PROJECT_ROOT, check=True, stdout=subprocess.DEVNULL,
                       env={**os.environ, "PYTHONUTF8": "1"})
        commands.append({"command": " ".join(cmd), "seconds": round(time.time() - t0, 1)})
        print(f"  done in {commands[-1]['seconds']} s", flush=True)

    final = res / "canonical" / args.run
    dest = res / "canonical_verify" / args.run if args.verify else final
    shutil.rmtree(dest, ignore_errors=True)
    for d, sub in OUTPUTS.items():
        (dest / d).mkdir(parents=True)
        for f in sorted((res / d / args.run / sub).iterdir()):
            if not f.is_file() or f.name in SKIP:
                continue
            if f.suffix == ".txt":  # no machine-specific paths in committed files
                text = f.read_text(encoding="utf-8").replace(str(PROJECT_ROOT) + os.sep, "").replace("\\", "/")
                (dest / d / f.name).write_text(text, encoding="utf-8", newline="\n")
            else:
                shutil.copy(f, dest / d / f.name)

    if args.verify:
        diffs = compare(dest, args.verify)
        print("\n".join(["DIFFERENT from " + str(args.verify), *diffs]) if diffs else f"identical to {args.verify} (numbers within 1e-6)")
        return 1 if diffs else 0

    manifest = {
        "run": args.run, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git("rev-parse", "HEAD"), "uncommitted_changes": dirty,
        "python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
        "cpu_count": os.cpu_count(), "packages": {p: version(p) for p in PACKAGES},
        "seed": cfg["seed"], "config": DEFAULT_CONFIG.relative_to(PROJECT_ROOT).as_posix(), "config_sha256": sha256(DEFAULT_CONFIG),
        "target_risk": cfg["gate"]["target_risk"], "dataset": expected["dataset"], "releases": expected["releases"],
        "inputs_sha256": actual, "commands": commands,
        "outputs_sha256": {f.relative_to(dest).as_posix(): sha256(f) for f in sorted(dest.rglob("*")) if f.is_file()},
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {dest.relative_to(PROJECT_ROOT).as_posix()}/manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

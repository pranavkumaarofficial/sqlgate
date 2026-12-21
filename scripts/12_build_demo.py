"""Build the files bundled with `sqlgate demo` (maintainers only; needs the BIRD data and both releases).

    python scripts/12_build_demo.py                      # the pooled Qwen3.6-35B-A3B + Qwen3.8-27B run
    python scripts/12_build_demo.py --run full_v2        # the course run

Writes src/sqlgate/demo/data/: the superhero database, every one of its questions with the saved model
outputs, the labels, and a gate fitted on the other 10 databases. All questions are included, not a selection.
Fails if the demo would not give the confidence and decision of that run's gate (Step 6) for every question.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys

import numpy as np
import pandas as pd

from sqlgate.config import PROJECT_ROOT, load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.decision.gate import DecisionGate, choose_threshold
from sqlgate.decision.portable import PortableGate
from sqlgate.execution.runner import read_executions
from sqlgate.features.build import ID_COLUMNS
from sqlgate.generation.generator import read_generations
from sqlgate.models.train import fit_gate

DB = "superhero"
SAMPLE_FIELDS = ["sql", "text", "extraction", "finish_reason", "tokens", "logprobs", "ranks", "top_logprobs",
                 "source_model"]  # source_model: pooled runs only


def model_names(gen_dir) -> list[str]:
    """Short names of the models that wrote the run, in source_model order."""
    meta = json.loads((gen_dir / "meta.json").read_text(encoding="utf-8"))
    settings = meta.get("source_settings") or [meta]
    return [s["settings"]["model"].split("/")[-1].split(":")[0] for s in settings]


def main() -> int:
    from sqlgate import demo

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="pool_q36_q38")
    RUN = ap.parse_args().run
    cfg = load_config()
    g, seed, paths = cfg["gate"], cfg["seed"], cfg["paths"]
    demo.DATA.mkdir(parents=True, exist_ok=True)
    ds = BirdDataset.from_config(cfg)
    shutil.copyfile(ds.db_path(DB), demo.DB_PATH)

    gens = read_generations(paths["generations"] / RUN)
    exes = read_executions(paths["executions"] / RUN / "executions.jsonl")
    keep = lambda s: {k: s[k] for k in SAMPLE_FIELDS if k in s}  # noqa: E731
    records = [{"question_id": q.question_id, "question": q.question, "evidence": q.evidence,
                "generation": {"greedy": keep(gens[q.question_id]["greedy"]),
                               "candidates": [keep(s) for s in gens[q.question_id]["candidates"]]},
                "elapsed": {"greedy": exes[q.question_id]["greedy"]["elapsed"],
                            "candidates": [e["elapsed"] for e in exes[q.question_id]["candidates"]]}}
               for q in ds.questions() if q.db_id == DB]
    raw = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    (demo.DATA / "replay.json.gz").write_bytes(gzip.compress(raw, 9, mtime=0))

    # The same fit as the superhero fold of scripts/07b_decision_gate.py: its questions are never seen.
    feats = pd.read_csv(paths["features"] / RUN / "features.csv")
    df = feats.merge(pd.read_csv(paths["executions"] / RUN / "labels.csv"), on="question_id", validate="one_to_one")
    cols = [c for c in feats.columns if c not in ID_COLUMNS]
    tr, te = df[df.db_id != DB], df[df.db_id == DB]
    (demo.DATA / "labels.json").write_text(
        json.dumps({int(q): int(v) for q, v in zip(te.question_id, te.label)}) + "\n", encoding="utf-8", newline="\n")
    fit = fit_gate(g["model"], tr[cols], tr["label"].to_numpy(), tr["db_id"].to_numpy(), seed, cfg["calibration"])
    thr = choose_threshold(tr["label"].to_numpy(), fit.oof_cal, g["target_risk"], g["threshold_method"], g["confidence"])
    gate_dir = (PROJECT_ROOT / "results/canonical" / RUN / "gate") if RUN == "full_v2" else paths["results"] / "gate" / RUN
    dec = pd.read_csv(gate_dir / "decisions.csv").set_index("question_id")
    served = dec.decision == "serve"
    meta = {"model": fit.name, "held_out_database": DB, "target_risk": g["target_risk"], "n_train": len(tr), "run": RUN,
            "language_models": model_names(paths["generations"] / RUN),
            "all_databases": {"coverage": float(served.mean()), "served_error": float(1 - dec.label[served].mean())}}
    full = DecisionGate(fit.model, fit.calibrator, cols, thr, g["abstain_below"], meta)
    portable = PortableGate.from_gate(full)
    np.testing.assert_allclose(portable.probability(te[cols]), full.probability(te[cols]), rtol=0, atol=1e-9)
    portable.save(demo.DATA)

    # End to end: queries run now, confidence and decision as in the run's gate.
    for r in records:
        qid, a = r["question_id"], demo.replay(r["question_id"])
        want = dec.loc[qid]
        if abs(a.confidence - want.p_cal) > 1e-6 or a.served != (want.decision == "serve"):
            raise SystemExit(f"question {qid}: demo {a.confidence:.6f}/{a.served}, gate {want.p_cal:.6f}/{want.decision}")
        for now, saved in zip(a.candidates, exes[qid]["candidates"], strict=True):
            if now["result_hash"] != saved["result_hash"]:
                raise SystemExit(f"question {qid}: a query returned a different result")
    for f in sorted(demo.DATA.iterdir()):
        print(f"  {f.stat().st_size / 1024:8.0f} KB  {f.name}")
    print(f"Gate: {fit.name}. All {len(records)} questions match {gate_dir / 'decisions.csv'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Compare SQLGate across language models (one row per generation run).

    python scripts/14_compare_models.py

Reads each run's saved outputs (labels, classifiers, gate, candidate selection, API usage) and writes
results/models/comparison.csv and comparison.md. The course model (full_v2) is read from
results/canonical/full_v2. Runs that have not finished a step show blanks for it. Costs are estimates from
the token counts and the Tinker price list (USD per million tokens, read 2026-12-20).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from sqlgate.config import PROJECT_ROOT, load_config

# run -> (model, total parameters from Hugging Face (active per token for MoE, from the name), price prefill / cached prefill / sample)
RUNS = {
    "full_v2": ("Qwen2.5-Coder-7B-Instruct-AWQ (course run, T4 GPU)", "7B", None),
    "qwen35_4b": ("Qwen3.5-4B", "4.7B", (0.10, 0.02, 0.50)),
    "qwen35_9b": ("Qwen3.5-9B", "9.7B", (0.30, 0.06, 0.807)),
    "qwen38_27b": ("Qwen3.8-27B", "27.8B", (0.50, 0.10, 3.50)),
    "qwen36_35b_a3b": ("Qwen3.6-35B-A3B", "36.0B, 3B active", (0.45, 0.09, 1.335)),
    "qwen4_35b_a3b": ("Qwen4-35B-A3B", "56.8B, 3B active", (0.12, 0.012, 0.96)),
    "gptoss_120b": ("gpt-oss-120b", "116.8B, MoE", (0.33, 0.066, 0.84)),
    "deepseek_v41_flash": ("DeepSeek-V4.1-Flash-1017", "763B, MoE", (0.35, 0.035, 1.40)),
    "qwen35_397b": ("Qwen3.5-397B-A17B", "403B, 17B active", (1.65, 0.33, 7.50)),
    "pool_q36_q38": ("Pool: Qwen3.6-35B-A3B + Qwen3.8-27B (10 samples)", "36.0B + 27.8B", None),
}
TARGET = 0.10


def run_row(run: str, cfg: dict) -> dict:
    model, size, price = RUNS[run]
    row: dict = {"run": run, "model": model, "parameters": size}
    canon = PROJECT_ROOT / "results/canonical/full_v2" if run == "full_v2" else None
    labels = cfg["paths"]["executions"] / run / "labels.csv"
    if labels.exists():
        lab = pd.read_csv(labels)
        row |= {"greedy_acc": lab.greedy_label.mean(), "majority_acc": lab.label.mean(), "oracle_acc": lab.any_label.mean()}
    cls = (canon / "classifiers" if canon else cfg["paths"]["results"] / "classifiers" / run / "platt") / "metrics.csv"
    if cls.exists():
        m = pd.read_csv(cls).set_index("model")
        row |= {"auc_agreement": m.roc_auc.get("baseline_agreement"), "auc_lr": m.roc_auc.get("logistic_regression"),
                "auc_rf": m.roc_auc.get("random_forest")}
    gate = canon / "gate" if canon else cfg["paths"]["results"] / "gate" / run
    if (gate / "gate_metrics.csv").exists():
        g = pd.read_csv(gate / "gate_metrics.csv")
        d = pd.read_csv(gate / "per_db.csv")
        for t in (0.05, TARGET):
            x = g[(g.model == "auto") & (g.method == "empirical") & (g.target == t)].iloc[0]
            y = d[(d.model == "auto") & (d.method == "empirical") & (d.target == t) & (d.coverage > 0)]
            tag = f"{round(t * 100)}"
            row |= {f"coverage_at_{tag}": x.coverage, f"served_error_at_{tag}": x.served_risk,
                    f"dbs_over_{tag}": f"{int((y.served_risk > t + 1e-9).sum())}/{len(y)}"}
    sel = (canon / "candidate_selection" if canon else cfg["paths"]["results"] / "candidate_selection" / run) / "metrics.csv"
    if sel.exists():
        s = pd.read_csv(sel).set_index("model")
        row["selection_acc_lr"] = s.selection_accuracy.get("logistic_regression")
    usage = cfg["paths"]["generations"] / run / "usage.jsonl"
    if usage.exists() and price:
        u = pd.DataFrame([json.loads(x) for x in usage.read_text(encoding="utf-8").splitlines() if x.strip()]).sum()
        fresh = u.prompt_tokens - u.cached_prompt_tokens
        row["est_cost_usd"] = (fresh * price[0] + u.cached_prompt_tokens * price[1] + u.completion_tokens * price[2]) / 1e6
        row["completion_tokens"] = int(u.completion_tokens)
    return row


def main() -> int:
    cfg = load_config()
    rows = [run_row(r, cfg) for r in RUNS if r == "full_v2" or (cfg["paths"]["generations"] / r).exists()]
    df = pd.DataFrame(rows)
    out = PROJECT_ROOT / "results/models"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "comparison.csv", index=False)
    pct = lambda v: "" if pd.isna(v) else f"{100 * v:.1f}%"  # noqa: E731
    num = lambda v: "" if pd.isna(v) else f"{v:.3f}"  # noqa: E731
    money = lambda v: "" if pd.isna(v) else f"${v:.2f}"  # noqa: E731
    lines = ["| Model | Size | Greedy | Majority vote | Any sample correct | ROC-AUC (RF) | Agreement alone | "
             "Served at 10% target | Error | DBs over | Served at 5% target | Error | Est. cost |",
             "|" + "---|" * 13]
    for _, r in df.iterrows():
        g = lambda k: r.get(k, float("nan"))  # noqa: E731
        lines.append(f"| {r.model} | {r.parameters} | {pct(g('greedy_acc'))} | {pct(g('majority_acc'))} | "
                     f"{pct(g('oracle_acc'))} | {num(g('auc_rf'))} | {num(g('auc_agreement'))} | "
                     f"{pct(g('coverage_at_10'))} | {pct(g('served_error_at_10'))} | {r.get('dbs_over_10', '') if isinstance(r.get('dbs_over_10'), str) else ''} | "
                     f"{pct(g('coverage_at_5'))} | {pct(g('served_error_at_5'))} | "
                     f"{money(g('est_cost_usd'))} |")
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SQLGate: project context for agents

> **Read this first.** The team (Shamitha, Nitish, Pranav) has already started building. This file explains the project, its fixed definitions, and its rules. It is **context, not a script**. The repository is the source of truth: read the existing code and follow its structure. Do not restructure, rename or re-plan unless asked. When the code and this file disagree, ask before "fixing" either one.

## 1. What we are building

A fully local text-to-SQL system with a machine-learning **reliability gate**. A small local LLM writes SQL. We execute several candidates, select one result, and a classical classifier predicts whether that result is correct. Confident answers are served, uncertain ones go to a bounded local repair step, and the system abstains if it still cannot trust the result.

- **Course:** COMPSCI 589 (Machine Learning), UMass Amherst, Fall 2026. Instructor: Prof. Bruno Castro da Silva.
- **Research focus:** the classifier and its evaluation, not SQL generation quality.
- **Deadline:** last week of December 2026.

## 2. Pipeline

```
question + schema + BIRD evidence
        │
        ▼
local LLM (Qwen2.5-Coder-7B-AWQ, vLLM) ── 5 sampled SQL candidates + 1 greedy (+ token logprobs)
        │
        ▼
execute each: SQLite, read-only, SELECT-only, timeout
        │
        ▼
group candidates by result ── serve the largest group (deterministic tie-break)
        │
        ▼
features ──► ML gate ──► P(correct)
                    ├── high → serve (local LLM may write a prose answer)
                    └── low  → local repair agent (bounded) → re-check → serve or abstain
```

The gate judges the **execution result**, before any prose is written. Prose is presentation only and is outside the ML.

**Extra experiment (E6), not the main design:** the classifier scores every candidate and the highest P is served instead of the majority vote. Code: `features/candidate.py`, `decision/candidate.py`, `scripts/06b_candidate_features.py`, `scripts/07e_candidate_selection.py`. It has one row per candidate and one label per candidate; everything is still reported per question. The definitions below are the main design's.

## 3. Fixed definitions (do not change without asking the team)

| Term | Definition |
|---|---|
| Unit of analysis | One row per **question** (not per candidate) |
| Result | Rows returned by executing a query on the database |
| Served answer | Result of the largest group of candidates that return the same result; fixed tie-break (highest mean logprob, see `configs/default.yaml`) |
| Label | `1` if the served result equals the gold query's result, else `0` |
| Result equality | BIRD's rule, as in `labeling/labeler.py`: compare as **sets of rows** (row order and duplicates ignored, `1 == 1.0`). Column order **does** matter and floats are **not** rounded, so our accuracy is comparable to published BIRD numbers |
| Gold SQL | Used **only** to create labels and evaluate. Never on the inference path |

## 4. Data

| Split | Size | Use |
|---|---|---|
| BIRD dev, cleaned (2025-11-06) | 1,534 questions, 11 DBs | **All training and evaluation**, with leave-one-database-out cross-validation (11 folds) |
| BIRD dev, original (2024-06-27) | 1,534 questions, 11 DBs | Only its database files are used. Its questions are not: 450 gold queries were fixed in the cleaned release |
| BIRD train | 9,428 questions, 69 DBs | **Not used** (generation for it would cost ~7 GPU hours on a free T4). Possible later as an extra held-out check |

- Each fold's test database is never seen in training, so every score is an unseen-database score.
- Do **not** use BIRD Mini-Dev for development. It comes from the dev databases.
- Downloads:
  - Train: `https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip`
  - Dev (includes DB files): `https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip`
  - Corrected dev: `https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106`
- License: CC BY-SA 4.0. Any released derivative must credit BIRD and keep the same license.

## 5. Features (per question)

| Group | Examples |
|---|---|
| Execution | success rate, error count, empty-result rate, execution time |
| Agreement | number of distinct results, largest-group size, result entropy |
| Model confidence | mean/min token logprob, output length; top-1 vs top-2 margin and entropy from the saved top-5 logprobs |
| SQL structure | joins, subqueries, aggregations, filters (SQLGlot) |
| Question–SQL fit | "how many" → COUNT, "per/each" → GROUP BY, "top/highest" → ORDER BY … LIMIT |

## 6. Models and evaluation

**Classifiers (scikit-learn):** Naive Bayes, Logistic Regression, Decision Tree, Random Forest, MLP. Calibrate with Platt or isotonic scaling.

**Baselines that every model must beat:** a threshold on agreement alone, and a threshold on mean logprob alone.

| # | Experiment | Metrics |
|---|---|---|
| E1 | Classifier comparison vs. baselines | ROC-AUC, PR-AUC, Brier, ECE |
| E2 | Feature-group ablation | Δ ROC-AUC |
| E3 | Unseen databases (leave-one-database-out, per-fold spread) | ROC-AUC / ECE per fold |
| E4 | Risk–coverage | Coverage at ≤10% served error, AURC |
| E5 | Selective repair: never / agreement filter / gate / gate + repair / always repair | Accuracy, coverage, repair success, latency |
| E6 (extra) | Answer selection: greedy / majority vote / classifier picks / oracle (any candidate correct), and the gate after each | Accuracy, coverage, served error |

## 7. Rules (invariants)

1. **Split by database.** Leave-one-database-out over the 11 dev databases (`data/splits.py`, saved in `data/splits/folds.csv`). The same folds in every experiment.
2. **Choose thresholds and calibration inside the training folds only.** Never on a fold's test database.
3. **No tuning on test folds.** Feature, model and hyperparameter choices use inner CV on the training folds; outer-fold scores are reported as they come out. (The 100-question pilot was used only to check generation settings.)
4. **Execute safely.** Read-only SQLite connection, SELECT-only, per-query timeout, frozen clock (`FIXED_NOW` in `execution/executor.py`).
5. **Reproducible traces.** Log every generation with model, prompt version, seed and sampling config. Traces are append-only; never overwrite raw generations.
6. **Every reported number** regenerates from saved traces with one command: `python scripts/10_canonical_run.py`. The report quotes `results/canonical/full_v2/` only, and `scripts/11_check_report.py` checks that it does. The 10% served error is a **target** set on training databases, not a guarantee on a new one.
7. **No LLM-as-judge labels.** Labels come only from executing queries and comparing results.
8. **Fully local at inference.** No external API calls in the serving path.

## 8. Known pitfalls

- **BIRD gold labels are noisy.** Published audits find substantial annotation errors. Hand-audit ~100 train "failures" and report the noise rate.
- **Result equality is not semantic equality.** Watch for ties, column order, extra columns and `ORDER BY` + `LIMIT` cases.
- **Repaired queries are a single query.** They have no 5-candidate agreement features, so the gate cannot score them as-is. Either re-sample around the repair or use an explicit acceptance rule, and report which.
- **Class imbalance.** Use PR-AUC, and don't lead with accuracy.
- **Compute.** Generation runs on a free Colab T4, which allows only a few GPU hours per account per day. Runs must stay resumable (see `generation/generator.py`), and a run can be continued from a teammate's account.

## 9. Scope priorities

| Priority | Items |
|---|---|
| Core | Generation + execution harness, feature dataset, 5 classifiers, E1–E4 |
| Extended | Bounded local repair agent, E5 |
| Extra | Learned answer selection, E6 (done; reported as an extra experiment) |
| Optional | FastAPI service, Streamlit dashboard |

Do not start optional work before the core is done unless the team asks.

## 10. Open decisions (the team decides; don't assume)

Decided: vLLM on a Colab T4 with Qwen2.5-Coder-7B-Instruct-AWQ; BIRD dev only, with leave-one-database-out folds. Main design: majority vote picks the answer, the classifier judges it (one row per question). Learned per-candidate selection is the extra experiment E6.

- Repair agent design and its acceptance rule
- Whether to add a clarify step (BIRD has no ground truth for it)

## 11. Working with the team

- The team owns the experimental design, the definitions in §3 and the final report. Propose changes; don't make them silently.
- Flag immediately anything that touches labels, splits, thresholds or the dev set.
- Prefer small, reviewable changes that match the existing code style.
- When a result looks too good, suspect leakage first.

## 12. Stack

Python · vLLM (or the team's chosen local inference) · Qwen2.5-Coder-7B · SQLite · SQLGlot · scikit-learn · NumPy/pandas · Matplotlib. Optional: FastAPI, Streamlit.

## 13. References

- Li et al., *BIRD*, NeurIPS 2023.
- Jin et al., *Pervasive Annotation Errors Break Text-to-SQL Benchmarks and Leaderboards*, arXiv:2601.08778, 2026.
- Tian & Zhang, *PV-SQL*, Findings of ACL 2026.
- Lee et al., *TrustSQL*, arXiv:2403.15879, 2024.
- Somov & Tutubalina, *Confidence Estimation for Error Detection in Text-to-SQL Systems*, AAAI 2025.
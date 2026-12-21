# SQLGate: Selective Answering for Local Text-to-SQL

Shamitha Theertha Prasanna, Nitish Rathore, Pranav Kumaar Sridhar\
COMPSCI 589 (Machine Learning), University of Massachusetts Amherst, Fall 2026

## Abstract

Language models that write SQL are often wrong, and a wrong table of numbers looks just as convincing as a
right one. SQLGate is a reliability layer for locally hosted text-to-SQL models. For each question it samples
several SQL queries, executes them read-only, selects the most common result, and uses a classical
classifier to estimate the probability that this result is correct. Answers above a threshold are served;
the rest are withheld. On the 1,534 questions of the BIRD development set, evaluated on databases never seen
in training, the course model (Qwen2.5-Coder-7B) answers 53.6% of questions correctly. With a 10% error
target, SQLGate answers 31.0% of questions, of which 10.5% are wrong. A follow-up study with eight newer
open-weight models (4.7B to 763B parameters) finds that accuracy plateaus at about 65%, that larger models
are harder to gate, and that pooling the samples of two mid-size models lets the gate answer 46.5% of
questions at 10.2% error.

## About this repository

SQLGate began as the course project for COMPSCI 589 (Machine Learning) at the University of Massachusetts
Amherst in Fall 2026, and was extended after the course submission.

- **Course version.** The tag [`course-submission`](https://github.com/pranavkumaarofficial/sqlgate/tree/course-submission)
  preserves the code, report source and saved results as they stood for the course: the course model,
  experiments E1 to E4 and E6, and the canonical run in `results/canonical/full_v2/`.
- **Added later.** The `sqlgate demo` command and the model sweep (Table 2), including the pooled-model gate.
- **Unchanged results.** Later work did not alter the course results. Table 1 and the report are produced
  from the saved canonical run, and `scripts/11_check_report.py` checks every reported number against it in CI.
  The PDF submitted for the course reported 30.8% answered at 9.7% error, from an earlier execution of the
  same code; the canonical run gives 31.0% at 10.5%. Re-executing the queries moves these figures by about
  two points ([docs/REPRODUCTION.md](docs/REPRODUCTION.md), Step 8).

## Results

All numbers are from leave-one-database-out evaluation: each of the 11 databases is scored by a model
trained on the other 10, with the serving threshold chosen on those 10 only.

**Table 1.** Course model, Qwen2.5-Coder-7B-Instruct-AWQ.

| Setting | Answered | Error of answered |
|---|---|---|
| Serve every answer | 100% | 46.4% |
| SQLGate, 10% error target | 31.0% | 10.5% |
| SQLGate, 5% error target | 6.6% | 4.0% |
| Agreement of the samples alone, 10% target | 0% | n/a |

The classifier (random forest) ranks right above wrong answers with ROC-AUC 0.882, against 0.772 for sample
agreement alone.

**Table 2.** Model sweep: the same questions, prompt, settings and protocol with other models.

| Model | Parameters | Accuracy | Answered at 10% target | Error |
|---|---|---|---|---|
| Qwen2.5-Coder-7B-AWQ (course) | 7B | 53.6% | 31.0% | 10.5% |
| Qwen3.5-4B | 4.7B | 50.3% | 15.1% | 11.3% |
| Qwen3.5-9B | 9.7B | 54.4% | 29.6% | 10.1% |
| Qwen3.8-27B | 27.8B | 65.1% | 31.0% | 10.7% |
| Qwen3.6-35B-A3B | 36.0B (3B active) | 62.8% | 34.7% | 10.1% |
| Qwen4-35B-A3B | 56.8B (3B active) | 63.9% | 26.8% | 10.9% |
| gpt-oss-120b | 116.8B | 53.5% | 13.5% | 9.7% |
| Qwen3.5-397B-A17B | 403B (17B active) | 65.1% | 13.5% | 16.4% |
| DeepSeek-V4.1-Flash | 763B | 63.7% | 30.1% | 11.3% |
| Qwen3.6-35B-A3B + Qwen3.8-27B, pooled | | 65.3% | **46.5%** | 10.2% |

Accuracy is majority vote over 5 samples (10 for the pooled pair). All metrics, including the 5% target and the
generation cost of each model, are in [results/models/comparison.md](results/models/comparison.md).

**Findings**

1. A learned gate beats every single-signal baseline. Even when all 5 samples agree, the course model's
   answer is right only 79.5% of the time, so agreement alone cannot serve anything at 10% error.
2. Accuracy stops improving with scale at about 65%: the 27.8B model matches the 403B model.
3. Larger models are harder to gate. Their samples agree even when they are wrong, and the ranking quality
   of agreement alone falls from ROC-AUC 0.772 (7B) to 0.613 (403B). For the 403B model the threshold does not
   transfer: the gate predicts 88.5% correct among served answers, but 83.6% are.
4. Agreement across two different models is a stronger signal than agreement within one: pooling raises the
   share answered from 34.7% to 46.5% at the same error, at twice the generation cost.

## Quick start

The demo replays saved model outputs on one bundled database. It needs Python 3.10 or newer and no GPU or
dataset download.

```bash
git clone https://github.com/pranavkumaarofficial/sqlgate.git
cd sqlgate
pip install .
sqlgate demo
```

```
Question    How many superheroes have blue eyes?

What happened
  query 1 of 10 (Qwen3.6-35B-A3B): 1 row  <- majority answer
  ...
  query 10 of 10 (Qwen3.8-27B): 1 row  <- majority answer
  10 of 10 queries agree on the answer.

Selected SQL
  SELECT COUNT(*)
  FROM superhero s
  JOIN colour c ON s.eye_colour_id = c.id
  WHERE c.colour = 'Blue'

Confidence  89% that this answer is correct (shown to the user from 84%)
Decision    SERVE
```

Other examples: `sqlgate demo 726` (wrong, withheld), `sqlgate demo 763` (wrong, served), `sqlgate demo 732`
(correct, withheld); also `--random`, `--list`, `--all` and `--json`.

The queries were written by the pooled pair of Table 2 and are executed on the database when the command
runs. The gate is a logistic regression trained on the other 10 databases, so it has never seen this one. A
test checks that all 129 questions receive the same confidence and decision as in the evaluation. Asking new
questions requires a language model server, which is not yet connected to the command line.

## Method

```mermaid
flowchart LR
    Q["Question, hint,<br/>database schema"] --> G["Language model<br/>5 samples + 1 greedy"]
    G --> E["Read-only execution<br/>time limit, fixed clock"]
    E --> S["Majority vote<br/>over results"]
    S --> F["75 features"]
    F --> C["Classifier<br/>P(correct)"]
    C --> D{"P above<br/>threshold?"}
    D -->|yes| A(["Serve"])
    D -->|no| W(["Withhold"])
```

**Generation.** The language model is used as-is and never trained. Each question receives one greedy query
and 5 samples at temperature 0.8 (top-p 0.95, at most 512 new tokens), with top-5 token log-probabilities.
The prompt contains the database schema with example values, BIRD's hint, and the question.

**Execution and labels.** Queries run on a read-only SQLite connection with a time limit and a fixed clock.
The served answer is the result returned by the most samples. Its label is 1 if it matches the result of
BIRD's reference query under BIRD's rule (rows compared as sets; column order matters). Reference queries are
used only for labels.

**Features.** 75 features per question in five groups:

| Group | Count | Examples |
|---|---|---|
| Execution | 13 | failure and empty-result rates, run time, shape of the served result |
| Agreement | 11 | size of the largest group, number of distinct results, entropy, greedy agreement |
| Confidence | 14 | mean and minimum token log-probability, top-1 margin, entropy, over the SQL tokens |
| SQL structure | 20 | joins, subqueries, aggregations, filters (parsed with SQLGlot) |
| Question-SQL fit | 17 | "how many" without COUNT, "each" without GROUP BY, "highest" without ORDER BY |

**Classifier and gate.** Naive Bayes, logistic regression, decision tree, random forest and an MLP are
compared against two one-feature baselines (agreement, mean log-probability). In each of the 11 folds, using
only the 10 training databases: hyperparameters are chosen by inner leave-one-database-out cross-validation,
probabilities are calibrated with Platt scaling on out-of-fold scores, and the serving threshold is the lowest
probability whose served error on those scores is at most the target. The test database is scored once.

## Experiments

**E1. Classifier comparison** (course model, Platt calibration, pooled over all 1,534 held-out predictions).

| Model | ROC-AUC | PR-AUC | ECE | Answered at 10% target | Error |
|---|---|---|---|---|---|
| Baseline: agreement | 0.772 | 0.734 | 0.022 | 0.0% | n/a |
| Baseline: mean log-probability | 0.692 | 0.707 | 0.023 | 1.7% | 15.4% |
| Naive Bayes | 0.821 | 0.809 | 0.089 | 7.5% | 10.4% |
| Logistic regression | 0.875 | 0.870 | 0.030 | 28.8% | 9.5% |
| Decision tree | 0.810 | 0.799 | 0.068 | 7.2% | 10.8% |
| Random forest | 0.882 | 0.883 | 0.034 | 31.2% | 10.5% |
| MLP | 0.867 | 0.862 | 0.040 | 26.1% | 9.3% |

Every classifier beats both baselines on all 11 databases. Random forest and logistic regression are not
distinguishable (difference +0.007 ROC-AUC, 95% interval by database [-0.001, +0.014]). With labels shuffled,
logistic regression scores 0.46 to 0.52.

**E2. Feature groups** (logistic regression, ROC-AUC 0.875 with all features).

| Group | Alone | Without it | Change [95% interval by database] |
|---|---|---|---|
| Execution | 0.778 | 0.830 | -0.045 [-0.064, -0.031] |
| Agreement | 0.792 | 0.853 | -0.022 [-0.031, -0.012] |
| Confidence | 0.780 | 0.869 | -0.005 [-0.017, +0.005] |
| SQL structure | 0.713 | 0.870 | -0.005 [-0.010, -0.000] |
| Question-SQL fit | 0.667 | 0.881 | +0.006 [+0.001, +0.012] |

**E3 and E4. Unseen databases and risk-coverage.** The threshold chosen in training is stable across folds
(0.82 to 0.85), but served error per database ranges from 0% to 29% and exceeds the 10% target on 5 of 11
databases. A more conservative threshold (95% upper confidence bound) halves the answered share to 16.9% and
still misses the target on 4 databases.

**E6. Choosing the query with the classifier.** Scoring every sampled query and serving the highest-scoring
one raises accuracy over majority vote by 1 to 3 points (course model: 53.6% to 56.8%; Qwen3.8-27B: 65.1% to
66.6%), but does not change how many questions the gate can answer.

**Model sweep.** Beyond Table 2, two extensions gave negative results. A majority vote over all 40 samples of
the eight new models reaches 65.9%, although at least one sample is correct for 82.3% of questions. An
adaptive policy that first tries the greedy query alone saves about 10% of generated tokens but exceeds the
error target for all three models tested (11.2% to 11.8%).

## Limitations

- **The error target is not a guarantee.** It is met on average over databases, not on each one, and fails for
  the largest model. A new database's base accuracy cannot be known from the other ten.
- **One benchmark.** Only the BIRD development set was used; results on other databases are untested.
- **Run-to-run variation.** Query run times are features, so re-executing the queries moves coverage and error
  by about two points. Each model was run once.
- **Hosted generation in the sweep.** The eight sweep models are open-weight and can be served locally, but in
  this study they ran on hosted Tinker machines. Local speed and memory were not measured.
- **Pooling was chosen after the sweep.** The pair was fixed before its run, but selected using the sweep's
  results.
- **Repair is not evaluated.** A bounded repair step for withheld questions is implemented but has not been
  run with a real model.

## Reproducing the results

Reproduce the course results from the saved executions (no GPU, about 40 minutes):

```bash
pip install -c requirements-canonical.txt -e . pytest tokenizers
gh release download exec-full_v2 -p exec_full_v2.zip && unzip -o exec_full_v2.zip -d .
python scripts/10_canonical_run.py --verify results/canonical/full_v2
python scripts/11_check_report.py
```

Reproduce one model of the sweep from its saved generations:

```bash
gh release download data-model-sweep -p qwen36_35b_a3b.zip && unzip -o qwen36_35b_a3b.zip -d .
python scripts/13_model_pipeline.py --run qwen36_35b_a3b --stage train
python scripts/14_compare_models.py
```

[docs/REPRODUCTION.md](docs/REPRODUCTION.md) describes every step from the raw data, including generation on a
Colab GPU or through Tinker, and the measured outcome of each step.

## Data

| Release | Contents |
|---|---|
| `data-full_v2` | generations of the course model |
| `exec-full_v2` | executions, labels, features, reference answers and folds of the course run |
| `data-model-sweep` | generations, executions and features of the eight sweep models, with checksums |

The questions and databases come from [BIRD](https://bird-bench.github.io/) (Li et al., NeurIPS 2023), cleaned
development set of 2025-11-06. Derived data is shared under CC BY-SA 4.0, as BIRD is.

## Repository layout

| Path | Contents |
|---|---|
| `src/sqlgate/` | the package: `data`, `execution`, `labeling`, `generation`, `selection`, `features`, `models`, `decision`, `agent` (repair), `pipeline.py`, `cli.py`, `demo/` |
| `scripts/` | numbered scripts, one per pipeline step |
| `configs/default.yaml` | all settings |
| `results/canonical/` | the saved course run behind the report, with a manifest |
| `results/models/`, `results/gate/`, `results/adaptive/` | summaries of the model sweep |
| `report/` | report source and `CLAIMS.md`, which maps each reported number to its source |
| `docs/` | the step-by-step reproduction guide |
| `notebooks/` | Colab notebooks for GPU generation |
| `tests/` | test suite (`python -m pytest -q`), run in CI with the report check |

## Citation

```bibtex
@misc{sqlgate2026,
  title  = {SQLGate: Selective Answering for Local Text-to-SQL},
  author = {Prasanna, Shamitha Theertha and Rathore, Nitish and Sridhar, Pranav Kumaar},
  year   = {2026},
  note   = {COMPSCI 589 course project, University of Massachusetts Amherst},
  url    = {https://github.com/pranavkumaarofficial/sqlgate}
}
```

## License

The code is released under the [MIT License](LICENSE). The bundled demo data and the data releases build on
BIRD and are shared under CC BY-SA 4.0; see [src/sqlgate/demo/data/README.md](src/sqlgate/demo/data/README.md).
Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

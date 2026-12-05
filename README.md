# SQLGate

**A reliability layer for local text-to-SQL.** COMPSCI 589 – Machine Learning course project.

A local language model (Qwen2.5-Coder-7B) writes SQL for a user's question. SQLGate then decides whether
the answer can be trusted. For each question it:

1. asks the model for **5 candidate SQL queries**,
2. runs them **read-only** on the database and picks the most common result,
3. uses a **machine-learning classifier** to estimate the chance that the answer is correct,
4. **serves** confident answers, sends doubtful ones to a **repair agent**, or **abstains**.

The language model is used as-is (never trained). The ML part of the project is the classifier that
predicts correctness.

---

## Contents

1. [Architecture](#1-architecture)
2. [Progress](#2-progress)
3. [One-time setup](#3-one-time-setup)
4. [Reproduction steps](#4-reproduction-steps)
5. [The dataset](#5-the-dataset)
6. [Design decisions](#6-design-decisions)
7. [Repository layout](#7-repository-layout)

---

## 1. Architecture

SQLGate has two halves:

- **Answering a question** (left in the diagram): what happens when someone asks something.
- **Building the classifier** (right): done once, offline, on BIRD. It produces the trained model the
  left half uses.

Green boxes are built. Grey boxes are still to do.

```mermaid
flowchart TD
    subgraph INF["Answering a question"]
        direction TB
        Q["Question + hint<br/>+ database schema"]
        G["Candidate generator<br/>Qwen2.5-Coder-7B, frozen<br/>5 samples, temperature 0.8"]
        E["Safe executor<br/>read-only, time limit, frozen clock"]
        S["Answer selector<br/>majority vote over results"]
        X["Feature extractor<br/>execution, agreement, confidence,<br/>SQL structure, question-SQL match"]
        C["Reliability classifier<br/>P(answer is correct)"]
        D{"Decision gate"}
        A["Repair agent<br/>tools: schema lookup, SQL check, execute<br/>max 3 attempts"]
        D2{"Re-check"}
        SERVE(["Serve answer"])
        ABS(["Abstain"])
        Q --> G --> E --> S --> X --> C --> D
        D -->|high confidence| SERVE
        D -->|low confidence| A
        A -->|repaired query| D2
        D2 -->|now reliable| SERVE
        D2 -->|still unsure| ABS
    end

    subgraph OFF["Building the classifier (offline, once)"]
        direction TB
        B[("BIRD dev<br/>1,534 questions, 11 databases")]
        R["Reference results<br/>gold SQL run once"]
        L["Labels<br/>1 = correct, 0 = wrong"]
        T["Feature table<br/>one row per question"]
        F["11 database folds"]
        M["Train and compare<br/>NB, LR, DT, RF, MLP"]
        B --> R --> L --> T --> M
        B --> F --> M
    end

    X -.->|features| T
    M -.->|trained model| C

    classDef done fill:#d4edda,stroke:#28a745,color:#000
    classDef todo fill:#eceff1,stroke:#90a4ae,color:#000
    class B,R,L,F,E done
    class G,S,X,C,D,A,D2,T,M todo
```

**Where each part lives and runs:**

| Component | Code | Runs on | Status |
|---|---|---|---|
| Data loader | `src/sqlgate/data/bird.py` | laptop | ✅ |
| Safe executor | `src/sqlgate/execution/executor.py` | laptop | ✅ |
| Reference results and labels | `src/sqlgate/labeling/labeler.py` | laptop | ✅ |
| Database folds | `src/sqlgate/data/splits.py` | laptop | ✅ |
| Candidate generator | `src/sqlgate/generation/` | **Colab GPU** | ⬜ |
| Answer selector | `src/sqlgate/selection/` | laptop | ⬜ |
| Feature extractor | `src/sqlgate/features/` | laptop | ⬜ |
| Reliability classifier | `src/sqlgate/models/` | laptop | ⬜ |
| Decision gate | `src/sqlgate/decision/` | laptop | ⬜ |
| Repair agent | `src/sqlgate/agent/` | **Colab GPU** (uses the LLM) | ⬜ |
| API and dashboard | `src/sqlgate/api/`, `src/sqlgate/dashboard/` | laptop + GPU for the LLM | ⬜ |

> The diagram is written in [Mermaid](https://mermaid.js.org/). GitHub renders it automatically. In
> VS Code, install the **Markdown Preview Mermaid Support** extension (`bierner.markdown-mermaid`) and
> open the preview (`Cmd/Ctrl+Shift+V`).

---

## 2. Progress

| Step | What | Status |
|---|---|---|
| 0 | Project structure, config, environment | ✅ Done |
| 0.1 | Connect VS Code to a Colab GPU | ✅ Done |
| 1.1 | Download and load the BIRD dataset | ✅ Done |
| 1.2 | Run SQL safely (read-only, time limits) | ✅ Done |
| 1.3 | Compare answers BIRD-style and save reference results | ✅ Done |
| 1.4 | Split questions into 11 folds, one per database | ✅ Done |
| 2 | Generate 5 candidate queries per question (Colab GPU) | ⏳ Next |
| 3 | Execute candidates, select an answer, label it | ⬜ |
| 4 | Extract reliability features | ⬜ |
| 5 | Train and compare classifiers | ⬜ |
| 6 | Decision gate (serve / verify / abstain) | ⬜ |
| 7 | Repair agent | ⬜ |
| 8 | Experiments 1–5 | ⬜ |
| 9 | API and dashboard | ⬜ |

---

## 3. One-time setup

### 3.1 Local machine

Requires Python 3.10 or newer.

```bash
git clone https://github.com/pranavkumaarofficial/cs589-project.git
cd cs589-project

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m pytest -q                # checks the install (data tests skip until Step 1.1)
```

### 3.2 Colab GPU (only needed for the language-model steps)

We run the language model on a free Colab GPU from inside VS Code.

1. In VS Code, install the extensions **Jupyter** (`ms-toolsai.jupyter`) and **Google Colab** (`google.colab`).
2. Reload VS Code (`Cmd/Ctrl+Shift+P` → *Developer: Reload Window*).
3. Open [notebooks/00_colab_gpu_check.ipynb](notebooks/00_colab_gpu_check.ipynb).
4. Click **Select Kernel** → **Colab** → **New Colab Server** → choose a **GPU** machine.
5. Sign in with Google when the browser opens, then **Run All**.

Expected result on the free tier:

| | Value |
|---|---|
| GPU | Tesla T4, ~15 GB VRAM, compute capability 7.5 |
| RAM / Disk | ~12 GB / ~110 GB |
| Python | 3.13 |

Things to know:
- Colab **cannot see files on your laptop**. Code reaches it through `git clone` or right-click → *Upload to Colab*.
  Data is downloaded inside Colab (Step 1.1) and kept on Google Drive (*Colab: Mount Google Drive to Server...*).
- Free sessions disconnect when idle and after a few hours, so the GPU scripts save progress as they go.

---

## 4. Reproduction steps

Run the steps in order. Each one says **why** it exists, **how** to run it, and **what you should see**.

**Everything so far, in one go** (~5 minutes on a laptop, after [setup](#31-local-machine)):
```bash
python scripts/01_download_bird.py       # Step 1.1  data
python scripts/02_reference_results.py   # Step 1.3  reference answers
python scripts/03_make_folds.py          # Step 1.4  folds
python -m pytest -q                      # expect: 47 passed
```

### Step 0 – Project structure

All settings live in one file, [configs/default.yaml](configs/default.yaml) (paths, model, number of
candidates, temperature, time limits, risk target). Code reads it through `sqlgate.config.load_config()`.

### Step 1.1 – Download and load the BIRD dataset

**Why:** every later step needs the questions and databases.

**Run:**
```bash
python scripts/01_download_bird.py
python -m pytest tests/test_bird.py -q
```

**What it does:**
- Downloads the official BIRD dev databases (`dev.zip`, 346 MB → 1.4 GB extracted) and the
  **cleaned 2025-11-06 questions** from Hugging Face, then deletes the zip files.
- Skips anything already downloaded, so it is safe to re-run.
- Checks that it finds 1,534 questions and 11 databases.

**Expected output:**
```
Questions: 1534 (expected 1534)
Databases: 11 (expected 11)
OK
```
and `8 passed` from the tests.

**Result on disk:**
```
data/raw/bird/
├── dev_20251106.json         # cleaned questions (the ones we use)
└── dev_20240627/
    ├── dev.json              # original 2024 questions (reference only, not used)
    └── dev_databases/        # 11 folders, each with <db>.sqlite + database_description/*.csv
```

**Code:** [src/sqlgate/data/bird.py](src/sqlgate/data/bird.py), class `BirdDataset`:

| Method | Returns |
|---|---|
| `questions()` | 1,534 `Question` objects: `question_id, db_id, question, evidence, gold_sql, difficulty` |
| `schema(db)` | tables, columns, primary keys, foreign keys |
| `sample_values(db, table, column)` | a few real values from a column (used in the prompt) |
| `descriptions(db)` | plain-English description of every column (used by the repair agent) |

**Findings:**
- Every table has a description file and every column is described.
- 4 description files are not UTF-8 (Windows-1252). The loader handles this.

### Step 1.2 – Run SQL safely

**Why:** we will run about 7,700 model-written queries. They must never change the data, never hang, and
never crash the pipeline. What happens when a query runs (error, empty, slow) also becomes one of the
feature groups.

**Run:**
```bash
python -m pytest tests/test_executor.py -q
```

**Expected output:** `21 passed`. The tests cover correct queries, wrong-but-valid queries, each error
type, blocked writes, timeouts, row limits and the frozen clock (see Step 1.3).

**Code:** [src/sqlgate/execution/executor.py](src/sqlgate/execution/executor.py), function
`execute(db_path, sql, timeout, max_rows)`. It never raises on bad SQL. It returns an `ExecutionResult`:

| Field | Meaning |
|---|---|
| `ok` | did the query run? |
| `rows`, `columns`, `n_rows` | the result |
| `truncated` | result had more than `max_rows` rows |
| `elapsed` | seconds taken |
| `error`, `error_type` | message and category: `syntax`, `no_such_table`, `no_such_column`, `ambiguous_column`, `function`, `timeout`, `blocked`, `multiple_statements`, `empty_sql`, `other` |

**Safety, in three layers:**
1. The database file is opened **read-only**.
2. An **authorizer** allows only reading (`SELECT`, reading columns, functions, recursive `WITH`).
   This also blocks `ATTACH` and temporary tables, which read-only mode alone does not.
3. A **time limit** stops long queries: 30 s for generated queries, 300 s for reference queries.

**Check against all 1,534 reference queries** (30 s limit, ~2.4 min):
- 1,531 run correctly. None is wrongly blocked by the safety rules.
- 3 are just slow: Q518 (33 s), Q1131 (106 s), Q701 (161 s). This is why reference queries get a
  300 s limit.

### Step 1.3 – Compare answers and save reference results

**Why:** each training example needs a label (1 = correct, 0 = wrong), made by comparing our answer
with the reference answer. We run the reference queries once and save their answers, so no later step
re-runs the slow ones.

**Run:**
```bash
python scripts/02_reference_results.py      # ~3.5 min, 4 parallel workers
python -m pytest tests/test_labeler.py -q
```

**Expected output:**
```
Saved 1534 records to .../data/reference/gold_results.jsonl
Succeeded: 1534   Failed: 0
Slowest: Q701 ~190s, Q1131 ~120s, Q518 ~40s
Empty results: 0
Single-value answers: 843
```
and `14 passed` from the tests.

**How two answers are compared (BIRD's rule):** a result is treated as a *set of rows*.

| Our answer vs. reference `[(1,'a'), (2,'b')]` | Same? |
|---|---|
| `[(2,'b'), (1,'a')]`: different row order | ✅ yes |
| `[(1,'a'), (2,'b'), (1,'a')]`: duplicate row | ✅ yes |
| `[(1.0,'a'), (2.0,'b')]`: `1` vs `1.0` | ✅ yes |
| `[('a',1), ('b',2)]`: swapped columns | ❌ no |
| `[(1,'a',None), (2,'b',None)]`: extra column | ❌ no |
| `[(1,'A'), (2,'B')]`: different case | ❌ no |

**Code:** [src/sqlgate/labeling/labeler.py](src/sqlgate/labeling/labeler.py)

| Function | Does |
|---|---|
| `results_match(a, b)` | compares two results directly with the rule above |
| `result_hash(rows)` | a short fingerprint of a result. Equal fingerprints ⇔ same answer. We store fingerprints instead of every row. |
| `label(our_result, reference)` | 1 if our result matches the saved reference, else 0. A query that failed or was cut off counts as 0. |
| `load_reference_results(path)` | reads `gold_results.jsonl` (fingerprint, row/column counts and a 10-row preview per question) |

**Finding: some reference answers depended on the clock.** Re-running every reference query showed
Q178 gave a different answer each time: it computes a card's age with `julianday('now')`, which changes
every second. A search found **39 reference queries** (25 in `financial`) using the current date or
time, mostly to compute ages. Their answers would change on New Year's Day, so labels made on different
days would disagree.

**Fix: freeze the clock.** Before any query runs, the executor replaces `'now'`, `CURRENT_TIMESTAMP`,
`CURRENT_DATE` and `CURRENT_TIME` with a fixed moment, **2026-12-04 12:00:00**
(`FIXED_NOW` in [executor.py](src/sqlgate/execution/executor.py)). This applies to reference and
generated queries alike, so both see the same "today". Noon keeps even a time-zone shift
(`'localtime'`, used by Q1121) inside the same year.

**Verified:** after the fix, re-running all 1,531 fast reference queries reproduces every saved
fingerprint exactly (0 mismatches).

### Step 1.4 – Database folds

**Why:** to measure whether the classifier works on a **database it has never seen**. With 11
databases we make 11 folds. Fold *k* tests on database *k* and trains on the other 10. Every question
is tested exactly once, and every experiment uses these same folds.

**Run:**
```bash
python scripts/03_make_folds.py
python -m pytest tests/test_splits.py -q
```

**Expected output** (`4 passed` from the tests):
```
fold  test database               test  train   simple/moderate/challenging
   0  california_schools            89   1445   36/23/30
   1  card_games                   191   1343   125/53/13
   2  codebase_community           186   1348   151/30/5
   3  debit_card_specializing       64   1470   43/17/4
   4  european_football_2          129   1405   65/50/14
   5  financial                    106   1428   24/25/57
   6  formula_1                    174   1360   117/43/14
   7  student_club                 158   1376   101/48/9
   8  superhero                    129   1405   81/33/15
   9  thrombosis_prediction        163   1371   50/85/28
  10  toxicology                   145   1389   67/36/42
Saved 1534 rows to .../data/splits/folds.csv
```

**Code:** [src/sqlgate/data/splits.py](src/sqlgate/data/splits.py)

| Function | Does |
|---|---|
| `make_folds(questions)` | question → fold number. Databases in alphabetical order, so the numbers never change. |
| `save_folds` / `load_folds` | write and read `data/splits/folds.csv` (`question_id, db_id, fold`) |
| `leave_one_database_out(db_ids)` | for training: yields `(test_db, train_rows, test_rows)` for each of the 11 folds |

**Finding: the folds differ a lot in difficulty.** `financial` is 54% challenging questions, while
`codebase_community` is 81% simple. Scores will vary a lot between folds, so we will report the
overall score **and** the spread across folds.

**The data layer (Step 1) is now complete.** Everything up to here runs on a normal laptop with no GPU.

### Next: Step 2 – Generate candidate queries (Colab GPU)

Coming next. Build the prompt (schema first, so it can be reused across questions on the same
database), load the 4-bit Qwen2.5-Coder-7B with vLLM on Colab, and generate 5 queries per question
with their token probabilities. Before the full run, a 20-question test measures speed and checks
accuracy is close to the expected ~47–49%.

---

## 5. The dataset

We use the **BIRD** text-to-SQL benchmark ([bird-bench.github.io](https://bird-bench.github.io/)),
dev split, **cleaned 2025-11-06 version**. License: CC BY-SA 4.0.

**Each question has:**

| Field | Example | Used for |
|---|---|---|
| `db_id` | `superhero` | which database to query |
| `question` | "How many superheroes have blue eyes?" | model input |
| `evidence` | "blue eyes refers to colour = 'Blue' ..." | model input (expert hint) |
| `SQL` | `SELECT COUNT(T1.id) FROM superhero ...` | **labels only**, never seen at inference |
| `difficulty` | `simple` | **analysis only**, never a feature |

**Size:** 1,534 questions over 11 databases (superhero, formula_1, financial, california_schools,
card_games, codebase_community, debit_card_specializing, european_football_2, student_club,
thrombosis_prediction, toxicology). Difficulty: 860 simple / 443 moderate / 231 challenging.

**Useful facts from our analysis:**
- No reference answer is empty, so an empty result from our model is a strong sign of a wrong answer.
- 55% of reference answers are a single value. 75% of reference queries use a join.
- Database schemas are 250–1,800 tokens of `CREATE TABLE` text.
- Reported accuracy of Qwen2.5-Coder-7B on this set: **49.2%**, which gives us a roughly balanced
  correct/incorrect split to learn from.

---

## 6. Design decisions

| Decision | Reason |
|---|---|
| Use the **cleaned 2025-11-06** questions, not the 2024 ones | 450 reference queries were fixed, and 252 of them now give a different answer. Old labels would be wrong ~16% of the time. |
| **Don't train** the language model | Not the point of the project. Not feasible on our hardware. It would leak the answers. |
| **5 samples from one model** at temperature 0.8 | How much the samples agree is a strong signal of correctness. |
| **Compare results BIRD-style** (rows as a set; order and duplicates ignored) | Matches the official metric, so our accuracy is comparable to the published 49.2%. |
| **Freeze the clock** at 2026-12-04 12:00:00 for every query | 39 reference queries use the current date (mostly for ages). Without this, labels would change over time. |
| **Save reference answers once** as fingerprints | Three reference queries take 40–200 s. Saving them also keeps reference answers out of the inference code. |
| **Leave-one-database-out** splits (11 folds), **the same folds in every experiment** | Tests whether the classifier works on a database it has never seen, and keeps experiments comparable. |
| Choose thresholds and calibration **inside the training folds only** (planned) | Tuning on the test database would make the results look better than they really are. |
| Run the model on **Colab (T4)** with a **4-bit AWQ** build | The full-precision 7B model doesn't fit in the T4's 15 GB. 4-bit costs ~1–2 points of accuracy. |
| Generate all candidates **in one setup** | Different tools or machines produce slightly different outputs, which would add noise to the features. |
| `difficulty` is **never a feature** | A real user's question doesn't come with a difficulty label. |

---

## 7. Repository layout

| Path | Purpose |
|---|---|
| `configs/default.yaml` | all settings |
| `data/` | dataset, generations, features, splits (not committed to git) |
| `notebooks/` | Colab GPU check and exploration |
| `scripts/` | numbered scripts, one per pipeline step |
| `src/sqlgate/data/` | BIRD loading ✅, database folds ✅ |
| `src/sqlgate/execution/` | safe SQL execution ✅ |
| `src/sqlgate/labeling/` | answer comparison and labels ✅ |
| `src/sqlgate/generation/` | prompts and candidate generation |
| `src/sqlgate/selection/` | majority-vote answer selection |
| `src/sqlgate/features/` | reliability features (5 groups) |
| `src/sqlgate/models/` | classifiers, training, calibration, evaluation |
| `src/sqlgate/decision/` | serve / verify / abstain gate |
| `src/sqlgate/agent/` | repair agent and its tools |
| `src/sqlgate/api/`, `src/sqlgate/dashboard/` | FastAPI service and Streamlit dashboard |
| `tests/` | tests (`python -m pytest -q`) |
| `results/` | figures and tables for the report (not committed) |

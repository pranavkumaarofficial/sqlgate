# SQLGate

**A reliability layer for local text-to-SQL.** COMPSCI 589 – Machine Learning course project.

A local language model (Qwen2.5-Coder-7B in the course run) writes SQL for a user's question. SQLGate then decides whether
the answer can be trusted. For each question it:

1. asks the model for **5 candidate SQL queries**,
2. runs them **read-only** on the database and picks the most common result,
3. uses a **machine-learning classifier** to estimate the chance that the answer is correct,
4. **serves** confident answers and withholds the rest (**abstains**).

A repair agent for the withheld questions is built but has not been evaluated.

The language model is used as-is (never trained). The ML part of the project is the classifier that
predicts correctness.

After the course, the same pipeline was rerun with 8 open-weight models from 4.7B to 763B parameters
([Step 12](#step-12--model-sweep-eight-open-weight-models)).

## Try it

Python 3.10 or newer. No GPU, no dataset download, about 1 MB of bundled data.

```bash
git clone https://github.com/pranavkumaarofficial/cs589-project.git
cd cs589-project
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

Answer
  COUNT(*)
  --------
  234
```

More to try: `sqlgate demo 726` (a wrong answer, withheld), `sqlgate demo 763` (a wrong answer SQLGate
trusts), `sqlgate demo 732` (a correct answer it withholds), `sqlgate demo --random`, `--list`, `--all`, `--json`.

**What is real here.** The SQL was written by two open-weight models, Qwen3.6-35B-A3B and Qwen3.8-27B, 5 queries
each, in the pooled run of [Step 12](#step-12--model-sweep-eight-open-weight-models), and saved. The demo runs
it on the database now, then picks the answer, computes the 75 features and applies the gate. The gate was trained on the
other 10 BIRD databases, so it has never seen this one. All 129 questions are included, and a test checks
that each gets the same confidence and decision as in the pooled run's results. To bundle the course model's
queries instead, run `python scripts/12_build_demo.py --run full_v2`.

**What it cannot do yet.** It replays saved questions. Asking your own question needs the language model on a
GPU, and that is not wired to the command line.

## Results and limits

| On 1,534 BIRD questions, each database unseen in training | |
|---|---|
| Answers that are wrong if everything is shown | 46.4% |
| SQLGate with a 10% error target | answers 31.0% of questions, 10.5% of those wrong |
| Ranking right above wrong answers (ROC-AUC, random forest) | 0.882, against 0.772 for sample agreement alone |

- **10% is a target, not a guarantee.** Error was above it on 5 of the 11 databases.
- **SQLGate is cautious.** It also withholds many correct answers.
- **Results move by about two points between runs**, because query run times are features.
- **One benchmark.** Databases outside BIRD have not been tested.

**Model sweep (Step 12).** Same questions, settings and protocol, with newer open-weight models:

| | Accuracy (majority vote) | Answered at the 10% target | Error of those |
|---|---|---|---|
| Qwen2.5-Coder-7B (course run) | 53.6% | 31.0% | 10.5% |
| Qwen3.8-27B | 65.1% | 31.0% | 10.7% |
| Qwen3.6-35B-A3B (3B active) | 62.8% | 34.7% | 10.1% |
| Qwen3.6-35B-A3B + Qwen3.8-27B, 10 samples pooled | 65.3% | 46.5% | 10.2% |

Accuracy stops rising at about 65%: a 27B model matches a 403B one. Larger models also become harder to
gate, because their samples agree even when they are wrong. Error was above 10% on 5 of the 11 databases
for the pooled pair.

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
    class B,R,L,F,E,G,S,X,T,M done
    class C,D done
    class A,D2 todo
```

**Where each part lives and runs:**

| Component | Code | Runs on | Status |
|---|---|---|---|
| Data loader | `src/sqlgate/data/bird.py` | laptop | ✅ |
| Safe executor | `src/sqlgate/execution/executor.py` | laptop | ✅ |
| Reference results and labels | `src/sqlgate/labeling/labeler.py` | laptop | ✅ |
| Database folds | `src/sqlgate/data/splits.py` | laptop | ✅ |
| Candidate generator | `src/sqlgate/generation/` | **Colab GPU** | ✅ |
| Answer selector | `src/sqlgate/selection/` | laptop | ✅ |
| Feature extractor | `src/sqlgate/features/` | laptop | ✅ |
| Reliability classifier | `src/sqlgate/models/` | laptop | ✅ trained and compared (Step 5) |
| Decision gate | `src/sqlgate/decision/` | laptop | ✅ |
| Repair agent | `src/sqlgate/agent/` | **Colab GPU** (uses the LLM) | 🟡 built, GPU run pending |
| One question end to end, `sqlgate demo` | `src/sqlgate/pipeline.py`, `cli.py`, `demo/` | laptop | ✅ saved outputs of the pooled run |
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
| 2 | Generate candidate queries (Colab GPU) | ✅ Done |
| 2.1 | ↳ Prompt builder and SQL extraction | ✅ Done |
| 2.2 | ↳ Generator (vLLM, resumable) | ✅ Done |
| 2.3 | ↳ Colab notebook and 1-question smoke test | ✅ Done |
| 2.4 | ↳ Pilot run on 100 questions | ✅ Done |
| 2.5 | ↳ Full run on 1,534 questions | ✅ Done (release `data-full_v2`) |
| 3 | Execute candidates, select an answer, label it | ✅ Done |
| 4 | Extract reliability features | ✅ Done |
| 5 | Train and compare classifiers | ✅ Done |
| 6 | Decision gate (serve / repair / abstain) | ✅ Done |
| 7 | Repair agent (extension) | 🟡 Built, **not evaluated**: the GPU run has not been done |
| 7b | Extra experiment (E6): the classifier picks which query to serve | ✅ Done |
| 8 | Experiments: E1–E4 and E6 ✅, E5 (repair) not evaluated | 🟡 |
| 8b–11 | Canonical run, protocol audit, report check | ✅ Done |
| 12 | Model sweep: 8 open-weight models, pooling, adaptive compute | ✅ Done |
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

**Reproduce the report (E1–E4, E6), no GPU, ~40 minutes.** Uses the shared execution results, so nothing
is executed or generated again:
```bash
# needs Python 3.10
pip install -c requirements-canonical.txt -e . pytest tokenizers      # the versions of the canonical run
gh release download exec-full_v2 -p exec_full_v2.zip && unzip -o exec_full_v2.zip -d .
python scripts/10_canonical_run.py --verify results/canonical/full_v2  # rerun, then compare with the saved results
python scripts/11_check_report.py                                      # report numbers = saved results
```
The saved results are in [results/canonical/full_v2/](results/canonical/full_v2/), with `manifest.json`
(commit, versions, seed, commands, checksums). [report/CLAIMS.md](report/CLAIMS.md) lists every number in the
report with its source file and command. The release is in a private repository: log in with `gh auth login`.

**Everything from the raw data** (~20 minutes more, after [setup](#31-local-machine); no GPU). Run times are
features, so executing the queries again moves coverage and served error by a couple of points:
```bash
python scripts/01_download_bird.py       # Step 1.1  data
python scripts/02_reference_results.py   # Step 1.3  reference answers
python scripts/03_make_folds.py          # Step 1.4  folds
gh release download data-full_v2 -p full_v2.zip && unzip full_v2.zip -d data/generations/   # Step 2 output
python scripts/05_execute_and_label.py   # Step 3    execute, select, label
python scripts/06_extract_features.py    # Step 4    feature table
python scripts/07_train_classifiers.py    # Step 5    classifiers vs baselines (~1 min)
python scripts/07b_decision_gate.py       # Step 6    decision gate (~1 min)
python scripts/07c_repair.py prepare      # Step 7    repair prompts (~30 s; the GPU part is below)
python -m pytest -q                      # expect: 127 passed
```

**Get the generated queries (Step 2 output) without a GPU.** The full run is published as a GitHub
release, [`data-full_v2`](https://github.com/pranavkumaarofficial/cs589-project/releases/tag/data-full_v2)
(9.6 MB zip, not in the git history). From the repo folder, with the [GitHub CLI](https://cli.github.com/)
logged in (`gh auth login`):
```bash
gh release download data-full_v2 -p full_v2.zip
unzip full_v2.zip -d data/generations/      # -> data/generations/full_v2/candidates.jsonl
```
The release notes give the code commit, the settings and a sha256 checksum of the zip. A new
generation run gets a new release (`data-full_v3`, ...); published ones are never replaced.

> Slow laptop? Reference query Q1131 can take over 300 s (it took 814 s on one of our laptops), and
> then `02_reference_results.py` reports it as failed. Raise `execution.gold_timeout_seconds` in
> the config and re-run.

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

### Step 2 – Generate candidate queries (overview)

For each question the model writes **5 sampled queries** (temperature 0.8) plus **1 "best guess"
query** (temperature 0, the single-query baseline for Experiment 5). Each query is saved with its
per-token probabilities. Nothing is executed in this step.

| Sub-step | What | Where |
|---|---|---|
| 2.1 | Prompt builder and SQL extraction | laptop |
| 2.2 | Generator (vLLM), saves after every batch and resumes after a disconnect | laptop (code), Colab (run) |
| 2.3 | Colab notebook: clone, install, download BIRD, 1-question smoke test | Colab |
| 2.4 | Pilot on 100 questions: speed, parse rate, accuracy check | Colab |
| 2.5 | Full run on 1,534 questions, saved to Google Drive | Colab |

### Step 2.1 – Prompt builder and SQL extraction

**Why:** the prompt decides what the model knows. Reading the SQL back reliably decides whether a
good answer is counted as good.

**Run:**
```bash
python -m pytest tests/test_prompts.py -q      # expect: 24 passed
```

**Code:** [src/sqlgate/generation/prompts.py](src/sqlgate/generation/prompts.py)

| Function | Does |
|---|---|
| `PromptBuilder(ds).messages(question)` | the chat messages (system + user) for one question |
| `PromptBuilder(ds).schema_text(db)` | a clean `CREATE TABLE` description of a database with example values (built once per database) |
| `prompt_hash(messages)` | fingerprint of a prompt, saved with every generation |
| `extract_sql(reply)` | pulls the SQL out of the model's reply and reports how it was found: `code_block`, `unclosed_block`, `bare_sql` or `none` |

**What the prompt looks like** (question 721, schema shortened):
```
[system] You are a SQLite expert. Given a database schema, an optional hint, and a question,
         write one SQLite query that answers the question. (+ 4 short rules)

[user]   Database schema:
         CREATE TABLE colour (
           id INTEGER PRIMARY KEY,
           colour TEXT  -- examples: 'No Colour', 'Amber', 'Auburn'
         );
         CREATE TABLE superhero (
           id INTEGER PRIMARY KEY,
           superhero_name TEXT,  -- examples: '3-D Man', 'A-Bomb', 'Abe Sapien'
           eye_colour_id INTEGER,
           ...
           FOREIGN KEY (eye_colour_id) REFERENCES colour(id)
         );
         ...
         Hint: blue eyes refers to colour = 'Blue' and eye_colour_id = colour.id;
         Question: How many superheroes have blue eyes?

         Return one SQLite query in a ```sql code block.
```

**Prompt rules and why:**

| Rule | Why |
|---|---|
| Schema **first**, question **last** | The schema is identical for every question on a database, so vLLM processes it once per database. Only ~155 tokens per prompt are question-specific. |
| We write our own clean `CREATE TABLE` text | BIRD's stored definitions are untidy: 6 tables keyed on several columns, 4 links that don't name their target column (one listed twice), 37 names with spaces or symbols. |
| 3 **example values** per column | Shows spellings and formats (`'Blue'`, dates like `'201112'`). Skipped for integer ID columns, which would only show 1, 2, 3. |
| Long examples cut at 40 characters, written `'text'...` | `...` outside the quotes, so the model doesn't copy a shortened value. |
| Line breaks in examples become spaces | A line break would end the `--` comment and corrupt the schema. A test caught this. |
| Column descriptions are **not** included | Too long. The repair agent looks them up only when needed. |
| Reference SQL and difficulty are **never** included | Tests check that no prompt contains its reference SQL. |

**Measured prompt length** (Qwen tokenizer, all 1,534 questions):

| | Tokens |
|---|---|
| Typical (median) prompt | 2,287 |
| Longest prompt | 5,001 (european_football_2, 199 columns) |
| Schema per database | 403 (toxicology) to 4,763 (european_football_2) |

So `max_model_len: 6144` (longest prompt + 512 for the answer) is enough.

**Checks:** every database's schema text is loaded into an empty SQLite database to prove it is
valid SQL. SQL extraction is tested on 10 reply styles (normal, several blocks, cut off, no block,
no SQL).

**Reproduce the length numbers:** `python scripts/04_generate_candidates.py --dry-run` (downloads only
Qwen's tokenizer, not the model).

### Step 2.2 – Generator

**Why:** generation is the one long GPU job (~1,534 × 6 queries). It has to survive Colab disconnects
without losing work, and every query must be reproducible.

**Run (laptop, no GPU):**
```bash
python -m pytest tests/test_generator.py -q                                      # expect: 8 passed
python scripts/04_generate_candidates.py --dry-run                               # prompt lengths
python scripts/04_generate_candidates.py --backend fake --run-name test --limit 5  # whole loop, fake model
```

**Run (Colab GPU, see Steps 2.3–2.5):**
```bash
python scripts/04_generate_candidates.py --run-name pilot100 --sample 100        # pilot
python scripts/04_generate_candidates.py --run-name full_v2                       # all 1,534
# add --out-root /content/drive/MyDrive/sqlgate/generations to save on Google Drive
```
Re-running the same command **resumes**: finished questions are skipped.

**Code:**

| File | Does |
|---|---|
| [generation/backends.py](src/sqlgate/generation/backends.py) | Talks to the model. `VLLMBackend` is the real model on the GPU (float16, prefix caching). `FakeBackend` returns canned SQL so the loop can be tested without a GPU. |
| [generation/generator.py](src/sqlgate/generation/generator.py) | `generate_run(...)`: groups questions by database, sends them in batches of 64 (= 384 requests), saves each batch as its own file, resumes after a crash |
| [scripts/04_generate_candidates.py](scripts/04_generate_candidates.py) | the command: `--sample`, `--limit`, `--run-name`, `--out-root`, `--backend`, `--dry-run` |

**Output** (one folder per run, e.g. `data/generations/pilot100/`):

| File | Contents |
|---|---|
| `meta.json` | model, sampling settings, prompt version, environment (GPU, vLLM version), start time |
| `parts/part-*.jsonl` | one file per finished batch, written whole (temp file, then rename) |
| `candidates.jsonl` | written when the run completes: every question, sorted by `question_id`. One line per question: `question_id`, `db_id`, `prompt_hash`, `greedy` (1 query), `candidates` (5 queries). **Later steps read this file**, or call `read_generations(run_folder)`, which also reads an unfinished run's parts. |
| `batches.jsonl` | seconds and tokens per batch (for speed numbers) |

Each saved query has: `sql`, `extraction` (how the SQL was found), `text` (full reply),
`finish_reason`, `n_tokens`, and per token: `tokens`, `logprobs` (model's log-probability of the
chosen token), `ranks` (1 = it was the model's top choice) and `top_logprobs` (the 5 highest
log-probabilities at that step, highest first). These are the model's raw probabilities, before
temperature and top-p. Step 4 builds the confidence features from these: with the top 5 we can also
measure how close the runner-up was (margin) and how spread out the choice was (entropy), not just the
probability of the chosen token. *The pilot run (`pilot100`) predates `top_logprobs` and doesn't have it.*

**Safeguards:**

| Safeguard | How |
|---|---|
| Reproducible | Sample *i* of question *q* uses seed `42·100000 + q·10 + i`. Each sample is a separate request with its own seed, because asking vLLM for 5 samples under one seed has, in some versions, returned identical copies. |
| Survives disconnects | Saves every batch of 64 questions to its own file in `parts/`, written to a temp file and renamed, so a file is either complete or absent. On restart, finished questions are skipped. A part file that is cut off anyway (e.g. Drive was still uploading when Colab was killed) loses only its unreadable lines, and those questions are redone. |
| Exits cleanly | On success **and** on error or interrupt, the script prints what happened, shuts vLLM down and exits, so the notebook cell never hangs. |
| Never mixes setups | Resuming with different settings (model, temperature, prompt version, ...) is refused. Use a new `--run-name`. |
| Pilot is fixed | `--sample 100` always picks the same 100 questions (seed 42). |

**Tests (on the fake model):** record format (including the top-5 log-probabilities), resume after a
simulated disconnect gives the same output as an uninterrupted run, a corrupted part file is redone
without losing the readable records, runs in the older single-file layout still resume, refusal to
mix settings (including resuming a run that has no top-5 log-probabilities), and that the same seeds
give the same queries while different seeds give different ones.

### Step 2.3 – Colab notebook and smoke test

**Why:** to prove the whole chain works on the GPU (install, model download, vLLM on a T4, token
probabilities, saving) on **one** question before spending time on many.

**Run:** open [notebooks/01_generate_on_colab.ipynb](notebooks/01_generate_on_colab.ipynb) on a Colab
GPU runtime ([setup](#32-colab-gpu-only-needed-for-the-language-model-steps)) and run the cells in order.

| Cell | Does | Time |
|---|---|---|
| 1 | check the GPU | seconds |
| 2 | mount Google Drive (folder `MyDrive/sqlgate/`) | seconds |
| 3 | clone the private repo (asks for a GitHub token, see below) | seconds |
| 4 | `pip install -e ".[llm]"` (vLLM + its PyTorch) | ~3–6 min |
| 5 | download BIRD. The zip is cached on Drive after the first session. | ~1–3 min |
| 6 | **smoke test**: `04_generate_candidates.py --run-name smoke --ids 721` | ~3–6 min (first model download ~5.5 GB) |
| 7 | run the 6 generated queries and compare each with the correct answer (234) | seconds |

**GitHub token** (the repo is private):
- Simplest: a **classic** token (GitHub → Settings → Developer settings → Personal access tokens →
  Tokens (classic)) with the `repo` scope and a short expiry (e.g. 30 days).
- Fine-grained tokens only work if the token's owner also owns the repo, so a collaborator's
  fine-grained token can't read it. The repo owner can create one with read-only *Contents* access.
- The notebook reads the token through a hidden input box, uses it once, and doesn't store it.

**What counts as success:** cell 6 finishes without errors, and cell 7 shows 6 queries, each with
tokens and log-probabilities, most of them returning 234.

**Known notebook quirk:** `pip install -e .` only takes effect in new Python processes. The
scripts (cell 6) see the package right away, but the notebook's own session doesn't. Cell 4
therefore also adds `src/` to `sys.path`. Without it, cell 7 fails with
`ModuleNotFoundError: No module named 'sqlgate'`.

**Results (2026-12-05, passed ✅):**

| Check | Result |
|---|---|
| Environment | vLLM 0.34.0, torch 2.14.0+cu130, Tesla T4. No fallback needed. |
| GPU memory | 6.45 GiB left for working memory after loading the model: room for ~105,000 tokens at once |
| Start-up | ~2–3 min per script run (`torch.compile` 27 s, GPU graph capture 17 s, plus loading) |
| Question 721 | **6/6 queries correct (234)**. 4 identical to the greedy query, plus 2 different correct ways of writing it (a subquery, and a column name without its table prefix). |
| Parsing | 6/6 clean code blocks, all `finish=stop` (none cut off), 26–31 tokens each |
| Probabilities | saved for every token. Identical queries got identical scores (mean −0.050), which confirms they are the model's raw probabilities. |
| Speed | 6 queries in 5.5 s for a single question (not batched, so not representative; see the pilot) |

### Step 2.4 – Pilot on 100 questions

**Why:** before the full run, measure real speed with batching and check on a meaningful sample
that the queries parse, run, and are about as accurate as expected.

**Run:** notebook cells 1–5 (setup), then **cell 8** (generate) and **cell 9** (report).
```bash
python scripts/04_generate_candidates.py --run-name pilot100 --sample 100 \
    --out-root /content/drive/MyDrive/sqlgate/generations
```

**The sample:** always the same 100 questions (seed 42): 55 simple / 28 moderate / 17 challenging
(the full set is 56% / 29% / 15%), from all 11 databases.

**The report (cell 9) shows:**

| Number | Meaning |
|---|---|
| time per question, projected full-run time | is the full run feasible in one session? |
| extraction / finish reasons | does the model follow the format, and is any reply cut off? |
| execution errors by type | how often generated SQL fails, and how |
| greedy accuracy | the plain single-query baseline (expected ~45–50%) |
| majority-of-5 accuracy | the answer SQLGate would select |
| any-of-5 correct | the best any selector could do |
| accuracy by agreement (5/5, 4/5, ...) | if this rises with agreement, our main feature carries signal |

**Results (2026-12-05, passed ✅):**

*Speed:* 100 questions in 265 s of generation (4 batches: 100 s, 111 s, 51 s, 4 s), i.e.
**2.7 s per question**, 157 tokens/s. Projected full run: **~70 min** (+ ~3 min start-up).

*Format:* 595/600 replies were clean code blocks. 5 hit the 512-token limit and were cut off.
Median query length is 54 tokens.

*Execution:* 99 of 600 queries (17%) failed. Mostly `no_such_column` (80), then
`no_such_table` (10), `syntax` (6), and one each of `ambiguous_column`, `timeout`, `function`.

*Accuracy* (100 questions, so each number is uncertain by about ±10 points):

| | Accuracy |
|---|---|
| Greedy (single temperature-0 query) | **55%** |
| Majority of 5 samples | 54% |
| At least one of the 5 correct | 63% |
| Simple / moderate / challenging (greedy) | 62% / 54% / 35% |

*Agreement vs. correctness* (majority answer):

| Samples agreeing | Questions | Correct |
|---|---|---|
| 5/5 | 40 | 78% |
| 4/5 | 19 | 63% |
| 3/5 | 15 | 27% |
| 2/5 | 11 | 64% |
| 1/5 (all different) | 8 | 0% |
| 0/5 (none ran) | 7 | 0% |

*What it means:*
- **Agreement carries a strong signal.** Answers are mostly right when the samples agree and always wrong when they don't. (3/5 vs 2/5 is out of order because each group has only 11–15 questions.)
- **Agreement alone isn't enough.** Even at 5/5, 22% of answers are wrong: the model makes the same mistake every time. Catching those needs the other feature groups, which is the reason for a classifier.
- **Labels are balanced** (~55% correct), which is good for training.
- **Majority voting didn't beat the greedy query** here, but the right answer was among the 5 samples 63% of the time, so a smarter selection has up to ~8 points to gain.
- **Wrong column names are the most common failure** (80 of 99 errors), a clear target for the repair agent.

*Known issue (fixed for Step 2.5):* the generation finished in ~5 min, but the notebook cell kept
running for 40+ min: vLLM's background process didn't shut down, which kept the cell's output pipe
open. Progress was also hidden, because the command's output went through `| tail -20`.

### Step 2.5 – Full run on 1,534 questions

**Why:** this produces the dataset every later step uses. Same settings as the pilot, which worked.

**Fixes made after the pilot:**

| Problem in the pilot | Fix |
|---|---|
| Cell kept running after the work was done | The script shuts vLLM down, stops leftover background processes, then exits (`VLLMBackend.close()` + `os._exit(0)` in the script) |
| No progress visible | The script sets `VLLM_LOGGING_LEVEL=WARNING` and prints progress immediately, so the notebook command needs no `grep`/`tail` |
| No times in `batches.jsonl` | Each batch now records `finished_at` |

**First attempt (2026-12-05, run `full`): stopped at 384 / 1,534.** The progress lines stop at
`384/1534 questions (... ~58 min left)` with no Python error: the Colab VM was taken away. That
account had already spent its free GPU time that day on the smoke test, the pilot and this run.
Speed was 52–228 s per batch of 32 questions (about 1.6–2.9 s per question; the first batches are
slower while vLLM compiles kernels).

**Changes made after the first attempt** (2026-12-06):

| Problem | Fix |
|---|---|
| Each batch was appended to one `candidates.jsonl` on Google Drive. Drive uploads in the background, so a killed VM can leave the file cut off, or missing recent batches. | Each batch is now its own file in `parts/`, written whole and then renamed. A cut-off part file loses only its own unreadable lines, which are redone. `candidates.jsonl` is written once, at the end. |
| Only the chosen token's log-probability was saved, which limits the confidence features. | Also save the top 5 log-probabilities per token (`top_k_logprobs: 5` in the config), for margin and entropy features. This has to be decided before the full run: adding it later would mean generating everything again. |
| An error or interrupt could leave the cell hanging on vLLM's shutdown, like the pilot did. | The script exits on error too, after saying the saved batches are kept. |
| Batches of 32 questions | 64 questions per batch, so the GPU waits less on the slowest query in each batch. A crash loses at most one batch (~2 min). |

Because of the top-5 change, the full run uses a new name, **`full_v2`**. The script refuses to
continue `full`, which was made without it, so that folder can be deleted.

**Run** (notebook cell 10. In a new Colab session, run cells 1–5 first):
```python
!pkill -f "[E]ngineCore" || true      # free the GPU if an old vLLM process is still alive
!python -u scripts/04_generate_candidates.py --run-name full_v2 --out-root {DRIVE}/generations
```
- Expected: ~70 min of generation + ~3 min model start-up. Progress prints after every 64 questions.
- Skip cells 6–9 (smoke test and pilot): they are done and each one uses GPU time.
- If the session disconnects: run cells 1–5 again, then cell 10. It continues where it stopped.
- Output: `MyDrive/sqlgate/generations/full_v2/` (`meta.json`, `parts/`, `batches.jsonl`, and at the
  end `candidates.jsonl`).

**Check progress** (notebook cell 11; needs only Drive, not a GPU): prints how many questions are
saved. **Finished** when cell 10 prints `All 1534 questions saved in .../candidates.jsonl`, and
`!wc -l {DRIVE}/generations/full_v2/candidates.jsonl` shows 1534.

**Handing the run over to a teammate** (e.g. when one person's Colab GPU time runs out). Resuming
only depends on the files in the output folder, so anyone can continue:

1. **Owner:** share the Drive folder `sqlgate` with the teammate as **Editor**.
2. **Teammate:** in Drive → *Shared with me* → right-click `sqlgate` → **Organize → Add shortcut → My
   Drive**. Colab only mounts *My Drive*, so without the shortcut the folder isn't visible at
   `MyDrive/sqlgate`.
3. **Make sure the previous session is stopped.** Two sessions on the same folder at once would
   generate the same questions twice (the duplicates are harmless, but the GPU time is wasted).
4. **Teammate:** notebook cells 1–5 (with their own GitHub token), then cell 10. The first line should
   read `1534 questions: N already done, M to go`.

If the settings differ (model, temperature, prompt version, seed), the script refuses to continue
instead of mixing setups. Each line of `batches.jsonl` records the GPU it ran on, so a run split
across machines stays traceable.

**Results (2026-12-06, passed ✅):** run `full_v2`, published as the release
[`data-full_v2`](https://github.com/pranavkumaarofficial/cs589-project/releases/tag/data-full_v2)
(see [Get the generated queries](#4-reproduction-steps)).

| Check | Result |
|---|---|
| Questions | **1,534 / 1,534**, none missing, every `db_id` matches BIRD |
| Queries | 9,204 (1 greedy + 5 samples per question), 7,670 distinct sample seeds as expected |
| Time | one session, 24 batches, **55 min** of generation on a Tesla T4 (vLLM 0.34.0), code at commit `517728e` |
| Format | 9,166 clean code blocks, 38 cut off (`unclosed_block`). 39 replies (0.4%) hit the 512-token limit, as in the pilot |
| Length | median 51 tokens per query |
| Log-probabilities | top-5 saved for every token, and consistent: the chosen token never beats the top-1, and rank-1 tokens equal it |

Accuracy numbers come from Step 3, which runs these queries.

### Step 3 – Execute candidates, select an answer, label it

**Why:** this turns the generated queries into the classifier's training data: for every question, the
answer SQLGate would serve, and whether it is correct.

**Run** (laptop, ~7 min with 6 workers; needs Steps 1.1, 1.3, 1.4 and the
[generated queries](#4-reproduction-steps)):
```bash
python scripts/05_execute_and_label.py                    # run full_v2; resumes if interrupted
python -m pytest tests/test_selector.py tests/test_runner.py -q   # expect: 12 passed
```

**Three parts, kept apart so labels can't leak into features:**

| Part | Code | Uses reference answers? | Output in `data/executions/full_v2/` |
|---|---|---|---|
| Run every query once, read-only, 6 in parallel. Identical SQL within a question runs once | [execution/runner.py](src/sqlgate/execution/runner.py) | no | `executions.jsonl`: per query: ran or not, error type, rows, columns, time, result fingerprint, 3-row preview |
| Majority vote over the 5 samples | [selection/selector.py](src/sqlgate/selection/selector.py) | **no** | `selection.csv`: served sample, agreement, distinct results, tie |
| Label served, greedy and any-of-5 answers | `label_hash` in [labeling/labeler.py](src/sqlgate/labeling/labeler.py) | yes | `labels.csv` (a separate file, so the feature code never reads it) |

Plus `summary.txt`, the report below.

**Selection rules** (`selection` in the config):
- Only samples that ran and weren't cut off at 500,000 rows vote. **An empty result counts as an
  answer**: judging it is the classifier's job, not the selector's.
- The largest group of samples with the same result wins. **Ties** go to the group whose most
  confident sample (highest mean token log-probability) is more confident, then to the lower sample
  index. The pilot report broke ties by sample order, so its majority numbers differ slightly.
- The greedy query does not vote; it is the single-query baseline.

**Results (2026-12-06):**

| | Accuracy |
|---|---|
| Greedy (1 query, temperature 0) | **50.8%** (published for this model: 49.2%) |
| Majority of 5 (served answer) | **53.6%** |
| At least one of the 5 correct (oracle) | 61.7% |

| Samples agreeing | Questions | Served answer correct |
|---|---|---|
| 5/5 | 667 | 79.5% |
| 4/5 | 232 | 58.6% |
| 3/5 | 227 | 37.4% |
| 2/5 | 167 | 27.5% |
| 1/5 | 153 | 16.3% |
| 0/5 (no sample ran) | 88 | 0% |

| Difficulty (analysis only) | n | Greedy | Majority | Any of 5 |
|---|---|---|---|---|
| simple | 860 | 63.6% | 65.3% | 74.3% |
| moderate | 443 | 40.0% | 44.7% | 52.6% |
| challenging | 231 | 24.2% | 26.8% | 32.0% |

By database, majority accuracy ranges from **14.2%** (`financial`, 54% challenging questions) and
28.1% (`california_schools`) to **85.3%** (`superhero`). The full table is in `summary.txt`.

*Execution:* 9,204 queries, of which 6,573 had to run (the rest repeated an earlier query's SQL).
1,599 (17.4%) failed: `no_such_column` 1,243, `ambiguous_column` 129, `syntax` 86, `function` 81,
`no_such_table` 33, `timeout` 16, other 11. 482 returned no rows; 1 was cut off at the row limit.

*What it means:*
- **Labels are balanced:** 53.6% correct, 46.4% wrong.
- **Agreement is a strong but incomplete signal.** Accuracy falls steadily from 79.5% (5/5) to 0%,
  but 1 in 5 unanimous answers is still wrong: the model repeats the same mistake. Those are what the
  other feature groups must catch.
- **An empty served result is always wrong** (95 of 95), consistent with no reference answer being
  empty.
- **Smarter selection could gain at most 8.1 points** (53.6% → 61.7%). That is the size of the gap for
  the open "learned selection" decision.
- **Spot check of unanimous but wrong answers** (`financial`, `california_schools`): all genuinely
  wrong under BIRD's rule, no labeling bug. Typical causes: right numbers in the wrong shape (extra
  columns, one row per group instead of one row), integer division (`COUNT(x) / 12` gives `1`, not
  `1.42`), sorting without excluding NULLs, a wrong filter value.

### Step 4 – Reliability features

**Why:** the classifier needs, for every question, numbers that describe how trustworthy the served
answer looks, using **only what SQLGate has at inference time**.

**Run** (laptop, ~5 s; needs Step 3):
```bash
python scripts/06_extract_features.py
python -m pytest tests/test_features.py -q      # expect: 9 passed
```

**Output** in `data/features/full_v2/`:

| File | Contents |
|---|---|
| `features.csv` | one row per question: `question_id`, `db_id`, `fold` (IDs for splitting, not features) + 75 features. **No labels**: join `labels.csv` from Step 3 only for training and evaluation |
| `feature_groups.json` | group name → feature columns, for the ablation (Experiment 2) |
| `summary.txt` | the report below |

**The 75 features, in 5 groups** (code in [src/sqlgate/features/](src/sqlgate/features/)):

| Group | n | Features |
|---|---|---|
| Execution ([execution.py](src/sqlgate/features/execution.py)) | 13 | success rate of the 5 samples; schema / timeout / other error counts; empty-result rate; mean run time; served answer: exists, empty, rows (log), columns, single value, NULL in the first rows, run time |
| Agreement ([agreement.py](src/sqlgate/features/agreement.py)) | 11 | largest group, its share, 2nd-largest group, margin between them, number of distinct results, valid samples, result entropy, tie; greedy query ran / agrees with the served answer; distinct SQL texts |
| Confidence ([confidence.py](src/sqlgate/features/confidence.py)) | 14 | served SQL: mean / min token log-prob, share of top-1 tokens, mean / min top-1 vs top-2 margin, mean / max top-5 entropy, length, cut off; mean / min log-prob and entropy over all 5 samples; greedy query's mean / min log-prob |
| SQL structure ([structure.py](src/sqlgate/features/structure.py), sqlglot) | 20 | parses; length; tables, joins, subqueries, aggregates, conditions, selected columns, literals; GROUP BY, ORDER BY, LIMIT, HAVING, DISTINCT, CASE, CAST, LIKE, UNION, window; **integer division** (a `/` where neither side is real) |
| Question–SQL fit ([consistency.py](src/sqlgate/features/consistency.py)) | 17 | question asks for a count / per-group / superlative / percentage / average / distinct values, and whether the SQL lacks the matching construct; evidence's quoted values: count, share found in the SQL, found only with different case (`'blue'` vs `'Blue'`); has evidence; question length |

**Design rules:**
- **No leakage.** Feature code never reads labels, reference answers, gold SQL or difficulty. A test
  parses every feature module and fails if it imports the labeler or touches `gold_sql` / `difficulty`.
- **Same served answer as Step 3.** The table re-runs the Step 3 selector; the script checks its
  agreement column matches `selection.csv`.
- **Confidence is measured on the SQL tokens only,** not on the ```` ```sql ```` fence around them,
  which the model writes with near-certainty and would only dilute the averages.
- **No usable sample (88 questions):** `has_served = 0`, served-result features are 0, and the
  SQL-based features describe the most confident sample. No missing values anywhere.
- **The greedy query is a feature source** (`greedy_agrees`, `conf_greedy_*`). It is generated anyway
  for the Experiment 5 baseline, so it is available at inference time.

**Results (2026-12-06):** 1,534 rows × 75 features, no missing values. One constant column,
`sql_has_union`: only 2 of 7,670 sampled queries use `UNION`, and neither was served. It is kept so
the columns stay fixed; constant columns carry no information and the classifiers ignore them.

*Leakage check:* each feature's ROC-AUC alone against the label, over all questions. It only looks
for features that are suspiciously good (> 0.95); it is **not** used to choose features (that would
tune on the test folds). None is above 0.95. Strongest: `agree_margin` 0.795, `agree_top` 0.793,
`conf_served_mean_lp` 0.706, `conf_greedy_mean_lp` 0.686, `greedy_agrees` 0.680; below 0.5 means
"more of it, more likely wrong": `conf_served_mean_entropy` 0.285, `sql_n_distinct` 0.299, length 0.31.

*Targeted features:* the integer-division flag fires on 41 questions, and only 4.9% of those are
correct. A served empty result is never correct (95 questions).

**Note on reproducing Step 3 on another machine:** labels depend on which candidate queries finish
within the 30 s limit, so a slower or faster laptop can change a handful of them. Rebuilt on a
second laptop, Step 3 gave 53.7% majority / 51.0% greedy (10 timeouts) against the 53.6% / 50.8%
above (16 timeouts). Train and report from **one** copy of `data/executions/full_v2/`.

### Step 5 – Train and compare classifiers

**Why:** this is the core of the project. A classifier reads a question's 75 features and predicts
P(served answer is correct). It has to beat the two one-signal gates (agreement alone, log-prob
alone) on databases it has never seen, and its probabilities must be trustworthy enough to set a
serving threshold on.

**Run** (laptop, ~1 min; needs Steps 3 and 4):
```bash
python scripts/07_train_classifiers.py                          # all 7 models, Platt calibration
python scripts/07_train_classifiers.py --calibration isotonic   # the other calibration
python -m pytest tests/test_models.py -q                         # expect: 6 passed
```

**Output** in `results/classifiers/full_v2/<calibration>/` (not committed; regenerate with the command):

| File | Contents |
|---|---|
| `predictions.csv` | per model and question: label, uncalibrated and calibrated P(correct), the fold's serving threshold |
| `metrics.csv` | pooled metrics over all 1,534 out-of-database predictions, per model (Experiment 1) |
| `per_fold.csv` | the same metrics per test database (Experiment 3) |
| `params.json` | hyperparameters chosen by inner CV, per model and fold |
| `summary.txt` | the report summarised below |

**How each fold is trained** (code in [src/sqlgate/models/](src/sqlgate/models/)). For each of the 11
test databases, using **only the other 10**:
1. choose hyperparameters by inner leave-one-database-out CV on ROC-AUC (small grids, [classifiers.py](src/sqlgate/models/classifiers.py));
2. get out-of-fold scores on the 10 training databases with those settings (inner LODO again);
3. fit the calibrator (Platt by default) on those out-of-fold scores;
4. choose the serving threshold: the lowest P(correct) whose served error rate on those out-of-fold scores is ≤ 10% (`gate.target_risk`);
5. refit on all 10 databases and score the test database once.

The test database's labels are used only to compute the reported numbers. A test checks the test
database never reaches tuning, calibration or the threshold. The two **baselines** are a logistic
regression on one feature (`agree_top`, `conf_served_mean_lp`). They are calibrated the same way, and
they rank exactly like the raw feature.

*Calibration detail:* the calibrator is fitted on asinh(log-odds) from `predict_log_proba`, not on
probabilities. Naive Bayes often gives probabilities at or extremely close to 0 or 1. Calibrating
those probabilities directly cut its ROC-AUC from 0.82 to 0.71. asinh keeps the order
and stops a few very confident wrong answers from flattening the Platt fit. Monotone calibration
never changes the ranking within a fold, so per-database ROC-AUC and the served sets do not depend
on this choice.

**Results (canonical run), Platt.** "Pooled" means over all 1,534 out-of-database predictions. AURC is
lower = better (0.130 for a perfect ranking, about 0.464 for a random one). Coverage and risk
describe serving P ≥ the threshold chosen in training.

| Model | ROC-AUC | PR-AUC | Brier | ECE | AURC | Coverage | Served error |
|---|---|---|---|---|---|---|---|
| Baseline: agreement | 0.772 | 0.734 | 0.181 | 0.022 | 0.300 | 0.0% | – |
| Baseline: mean log-prob | 0.692 | 0.707 | 0.221 | 0.023 | 0.320 | 1.7% | 15.4% |
| Naive Bayes | 0.821 | 0.809 | 0.178 | 0.089 | 0.246 | 7.5% | 10.4% |
| Logistic regression | 0.875 | 0.870 | 0.142 | 0.030 | 0.207 | 28.8% | 9.5% |
| Decision tree | 0.810 | 0.799 | 0.182 | 0.068 | 0.251 | 7.2% | 10.8% |
| **Random forest** | **0.882** | **0.883** | **0.139** | 0.034 | **0.199** | **31.2%** | 10.5% |
| MLP | 0.867 | 0.862 | 0.149 | 0.040 | 0.212 | 26.1% | 9.3% |

What it means:
- **Every classifier beats both baselines** on all 11 unseen databases. The best gain over agreement
  alone is +0.110 ROC-AUC (95% interval by database [+0.087, +0.137]).
- **Random forest and logistic regression are tied**: +0.007 ROC-AUC, interval by database
  [−0.001, +0.014], ahead on 6 of 11 databases.
- **Agreement alone cannot serve anything at ≤ 10% error.** Even 5/5 agreement is correct only
  79.5% of the time. The classifier serves about 30% of questions at about 10% error, against 53.6%
  overall accuracy.
- **10% is a target, not a guarantee.** Pooled error at the training threshold is 10.5% for random forest,
  and it ranges from 0% (financial, 3 answers served) to 29% (california_schools, 7 served).
- **Calibration does not transfer evenly across databases.** Pooled ECE is ~0.03, but the
  per-database mean is ~0.09. Accuracy per database ranges from 14% (financial) to 85% (superhero),
  and a model trained on the other 10 cannot know a new database's base rate.
- **Isotonic** calibration slightly lowers ROC-AUC (ties) and overshoots the risk target (LR
  coverage 34.6% at 12.5% error). Platt stays the default.

*Checks that the gain is not leakage:*
- with labels shuffled (5 times), logistic regression scores ROC-AUC 0.46–0.52;
- on the 1,351 questions with a non-empty served answer, it scores 0.84 (agreement 0.76);
- among questions where all 5 samples agree, it still separates right from wrong at 0.76.

*What the model leans on:*
- **Result shape matters.** Served answers with 1 column are right 66% of the time; with 4 or more,
  5%. Of the 624 wrong served answers, 176 have a different number of columns from the gold answer,
  and 114 of those have *extra* columns. BIRD's strict rule counts these as wrong. So part of the
  gate's skill is predicting that strictness, not only wrong SQL (see the pitfalls in CLAUDE.md).
- Which feature groups matter: see Step 8 (E2).

### Step 6 – Decision gate (serve / repair / abstain)

**Why:** turn P(correct) into an action. Confident answers are served, the rest go to the repair
agent (Step 7), and the system abstains if repair cannot make them trustworthy. The serve threshold
sets the trade-off between answering more questions (coverage) and answering wrongly (risk).

**Run** (laptop, ~1 min; needs Steps 3 and 4):
```bash
python scripts/07b_decision_gate.py
python -m pytest tests/test_gate.py -q      # expect: 5 passed
```
Settings are under `gate:` in [configs/default.yaml](configs/default.yaml): the risk target (10%), the
threshold method, the model (`auto`), and an optional `abstain_below`.

**How it works** (code in [src/sqlgate/decision/gate.py](src/sqlgate/decision/gate.py)):
- **The model is chosen without the test database.** With `model: auto`, each fold fits all five
  classifiers on its 10 training databases and keeps the one with the best out-of-fold ROC-AUC.
  Random forest won 10 folds and logistic regression 1.
- **The serve threshold is chosen on the training databases' out-of-fold probabilities:**
  - `empirical`: the lowest P whose served error is ≤ the target;
  - `ucb`: the lowest P whose served error is ≤ the target with 95% confidence (Clopper–Pearson).
    It is more conservative.
- **`decide(p)`:** P ≥ threshold → serve. Otherwise → repair, or abstain at once if P <
  `abstain_below`, which is off by default. Until Step 7 exists, "repair" counts as abstaining.
- **The deployable gate** is fitted on all 11 databases and saved as
  `results/gate/full_v2/gate.joblib` (`DecisionGate.load(...).decide(feature_table)`). Its settings
  are in `gate.json`: random forest, serve threshold 0.848.

**Output** in `results/gate/full_v2/`: `decisions.csv` (per question), `gate_metrics.csv`, `per_db.csv`,
`gate.joblib`, `gate.json`, `summary.txt`.

**Results (canonical run) on unseen databases.** Serving everything gives 100% coverage at 46.4% error.

| Gate | Target | Coverage | Served error | Databases over target |
|---|---|---|---|---|
| **SQLGate, empirical** | 10% | **31.0%** | **10.5%** | 5 / 11 (worst 28.6%) |
| SQLGate, ucb | 10% | 16.9% | 8.9% | 4 / 11 (worst 27.3%) |
| SQLGate, empirical | 5% / 15% / 20% | 6.6% / 45.8% / 55.8% | 4.0% / 15.1% / 20.1% | 1 / 6 / 8 of 11 |
| Agreement alone | 10% | 0% | – | |
| Agreement alone | 20% | 18.8% | 27.8% | 5 / 5 |
| Mean log-prob alone | 10% | 1.7% | 15.4% | 1 / 6 |

What it means:
- **Close to the target, not below it.** The gate answers 475 of 1,534 questions (31%), and 50 of them are
  wrong (10.5%; 95% interval by database 7.6–13.8%). Neither one-signal baseline can serve anything useful.
- **Per database, the target is not guaranteed.** The threshold is stable across folds (0.82–0.85), but
  served error ranges from 0% to 29% and is over the target on 5 of 11 databases. Some of it is small
  numbers: california_schools serves 7 answers, 2 of them wrong.
- **The UCB threshold does not fix this.** It nearly halves coverage and still misses the target on 4
  databases, because its confidence bound assumes the new database looks like the training ones.
- **Results move between runs.** An earlier run on another laptop's execution results gave 30.8% at 9.7%.
  See "Why two runs differ" in Step 8.

**What goes to repair** (1,059 questions, 69%, at the 10% setting):

| Group | n | Share | Implication for repair |
|---|---|---|---|
| Already correct, withheld by the gate | 397 | 37% | repair must not break these: needs a strict acceptance rule |
| Wrong, but another of the 5 samples was right | 123 | 12% | fixable by choosing a different sample, no new SQL needed |
| Wrong, and no sample was right | 539 | 51% | needs genuinely new SQL |

### Step 7 – Repair agent (extension, not evaluated)

> **No repair results exist.** The code is tested with a stand-in model only. Do not quote repair as an
> improvement until the GPU run below has been done and re-checked.

**Why:** 69% of questions are not served at the 10% risk target. Repair gives the model a second,
better-informed try at those questions: its earlier attempts, what went wrong with them, and facts
looked up in the database. The same gate then decides whether to trust the new answer.

**Design.** These are proposals for the team: CLAUDE.md §10 leaves the repair design and its
acceptance rule open.
- **The tools run in a fixed order, not by the model's choice** ([src/sqlgate/agent/tools.py](src/sqlgate/agent/tools.py)).
  A 7B model is unreliable at calling tools, and a fixed procedure is reproducible. All tools are
  read-only:
  - closest real names for a missing column or table, searched in every table;
  - where a quoted value actually occurs, and how it is spelled (`'blue'` is stored as `'Blue'`);
  - BIRD's column descriptions for the columns the query uses.
- **Repair prompt** ([repair_agent.py](src/sqlgate/agent/repair_agent.py)):
  - the first prompt's schema, hint and question, so vLLM's prefix cache still applies;
  - up to 3 distinct earlier attempts, the served one first, each with its SQL, vote count and outcome
    (error / no rows / shape and first rows);
  - a list of checks: missing names → similar names, value spelled differently, integer division,
    several columns, NULLs, samples disagree, column notes.
  - The model is told to return an earlier query unchanged if it is right. This matters because 37%
    of the repaired questions are already correct.
- **Acceptance.** Each repair is run like the first pass: 5 samples + 1 greedy query. So the repaired
  answer has every feature, and the same per-fold gate and threshold re-check it. This is the
  "re-sample around the repair" option from CLAUDE.md §8.
- **Bounded.** One round = one generation per question. Questions still not trusted can go to another
  round; `agent.max_repair_attempts: 3` caps the rounds.
- **No leakage.** The agent sees only the question, hint, schema, database and earlier attempts. A
  test fails if agent code imports the labeler or reads `gold_sql` / `difficulty`.
- **Prompts fit the model.** A prompt over `max_model_len − max_new_tokens` is shortened: column notes
  are dropped first, then extra attempts, then the SQL is cut.

**Run.** It has three parts; only the middle one needs a GPU.

1. **Laptop:** prepare the repair prompts (~30 s; needs Step 6).
   ```bash
   python scripts/07c_repair.py prepare               # -> data/repair/repair_r1/prompts.jsonl (9 MB)
   python scripts/07c_repair.py prepare --show 1471   # print one question's repair prompt
   ```
   Result (canonical run): 1,059 prompts with a median of 2,535 tokens. 8 were shortened, and one
   (5,637 tokens) is still 5 tokens over the limit of 5,632. Checks added: column notes 1,004, missing names
   578, samples disagree 513, several columns 452, NULLs 121, other errors 89, value not found 84, ambiguous
   column 62, integer division 39, value spelled differently 12.

2. **Colab GPU** (~45–60 min on a T4: prompts are longer; the full first pass took 55 min for 1,534 questions). Upload
   `prompts.jsonl` to `MyDrive/sqlgate/repair/repair_r1/`. Run cells 1–4 of the notebook (GPU,
   Drive, clone, install; BIRD is not needed), then:
   ```python
   !python scripts/07c_repair.py generate --run-name repair_r1 \
       --prompts {DRIVE}/repair/repair_r1/prompts.jsonl --out-root {DRIVE}/generations
   ```
   It is resumable like Step 2: if the VM dies, run it again, from any teammate's account. The
   clone must include this code, so the branch has to be pushed first.

3. **Laptop:** copy `MyDrive/sqlgate/generations/repair_r1/` to `data/generations/repair_r1/`, then:
   ```bash
   python scripts/05_execute_and_label.py --run repair_r1
   python scripts/06_extract_features.py --run repair_r1
   python scripts/07d_recheck_repairs.py --run repair_r1   # -> results/repair/repair_r1/
   ```
   The report compares four policies: serve everything / gate only / gate + repair re-checked /
   gate + repair always served. It also shows the repair's effect (wrong → right, right → wrong),
   the error among accepted repairs against the 10% target, and GPU seconds per question. Those are
   the Experiment 5 numbers for these questions.

```bash
python -m pytest tests/test_agent.py -q      # expect: 5 passed
```
Tested end to end on a laptop with the fake model (prepare → generate → execute → features →
re-check, and a chained round 2). **No real repair results yet:** the GPU run is pending.

### Step 7b – Extra experiment E6: the classifier picks the query

This is not the main design. SQLGate serves the majority answer (Steps 3–6); E6 asks what would change if the
classifier chose instead.

**Why:** Steps 4–6 let majority vote pick the answer and the classifier only judge it. But on 124
questions majority vote is wrong while another sample was right, and majority vote (53.6%) is 8.1 points below the oracle
(61.7%, any of the 5 samples right). Here the classifier scores **every candidate** and the best one
is served.

**Run** (needs Step 3; the training takes ~15 min on CPU, so run it on Colab):
```bash
python scripts/06b_candidate_features.py       # ~10 s -> data/features/full_v2/candidate_*.csv
python scripts/07e_candidate_selection.py      # LR + RF -> results/candidate_selection/full_v2/
python -m pytest tests/test_candidate.py -q    # expect: 5 passed
```

**How it works:**
- **Features** ([features/candidate.py](src/sqlgate/features/candidate.py)): one row per candidate that ran
  (6,310 rows from 1,446 questions; the other 88 have no runnable query and are never served). The
  same five groups, describing that candidate, plus 5 agreement columns about where it stands: how
  many samples share its result, its share, its gap to the largest group, its group's rank, whether
  it is in the majority group. `greedy_agrees` compares the greedy query with this candidate.
- **Labels** go to their own file, `candidate_labels.csv`: 1 if this candidate's result matches gold.
- **Training:** the same Step 5 code (`fit_gate`), with rows grouped by database, so all candidates
  of a question stay on the same side of every split. The serving threshold is chosen on the training
  databases' out-of-fold scores **at question level**: pick each training question's best candidate,
  then the lowest P whose served error is ≤ 10%.

**Results (2026-12-12), unseen databases:**

| How the answer is chosen | Accuracy |
|---|---|
| Greedy query | 50.8% |
| Majority vote | 53.6% |
| Classifier picks, logistic regression | 56.8% |
| Classifier picks, random forest | 56.1% |
| Oracle (any of 5 right) | 61.7% |

| Gate with a 10% error target | Coverage | Served error |
|---|---|---|
| Majority vote + gate, LR | 28.8% | 9.5% |
| Majority vote + gate, RF | 31.2% | 10.5% |
| Classifier picks + gate, LR | 27.7% | 10.4% |
| Classifier picks + gate, RF | 32.0% | 9.6% |

What it means:
- **The classifier picks slightly better answers.** +3.2 points with LR (95% interval by database
  [+1.9, +4.3], better on 10 of 11 databases) and +2.5 with RF ([+1.8, +3.2], all 11). LR changes the
  answer on 154 questions: 59 wrong → right, 10 right → wrong.
- **Gating is not clearly different.** Coverage changes by +0.8 points with RF ([−2.3, +3.8]) and −1.1 with
  LR ([−2.8, +0.7]). So majority vote + gate stays the main design.
- Candidate-level ROC-AUC: LR 0.863, RF 0.872.

**Repair from this gate** (Step 7 with the per-candidate gate). `07e` also writes
`results/candidate_selection/full_v2/decisions.csv`: serve / repair per question for `--gate-model`
(default `random_forest`). Step 7 reads it unchanged:

**On Colab, all in one go:** [notebooks/02_repair_on_colab.ipynb](notebooks/02_repair_on_colab.ipynb) runs
the RF gate, prompts, GPU generation and re-check, using the `data-full_v2` and `exec-full_v2` releases.
The commands it runs:
```bash
python scripts/07c_repair.py prepare --decisions results/candidate_selection/full_v2/decisions.csv   # laptop, ~30 s
# Colab GPU: the same generate command as Step 7
python scripts/05_execute_and_label.py --run repair_r1
python scripts/06b_candidate_features.py --run repair_r1
python scripts/07d_recheck_repairs.py --run repair_r1 --design candidate
```
`--design candidate` re-scores every repaired candidate with the per-candidate model of each fold (refitted
on the other 10 databases' first-pass candidates), keeps the best one and applies the same fold threshold.
Check: re-checking an unchanged copy of the first-pass answers gives the same choices and labels, and P
within 0.04 (only the two run-time features change between executions).
With the LR gate, 1,109 questions go to repair: 490 already correct, 75 where another sample is correct,
544 where none is.

### Step 8 – E2, uncertainty, audit and the canonical run

| Script | What it does | Output |
|---|---|---|
| `08_run_experiments.py` | E2 (feature-group ablation), 95% intervals that resample whole databases, leakage checks | `results/experiments/` |
| `08b_report_facts.py` | dataset, prompt, generation and execution facts quoted in the report | `results/canonical/full_v2_facts/` |
| `08c_run_to_run_sensitivity.py` | how much coverage and served error move between runs | same |
| `09_protocol_audit.py` | checks folds, label isolation, gold-SQL isolation, candidate grouping; per-database results | `results/protocol_audit/` |
| `10_canonical_run.py` | checks the inputs, runs 07, 07b, 07e, 08 and 09, saves everything with a manifest | `results/canonical/full_v2/` |
| `11_check_report.py` | every number in the report equals the saved result; `--write` updates `report/CLAIMS.md` | exit code (runs in CI) |

**E2: ROC-AUC of logistic regression with and without each group** (all 75 features: 0.875):

| Group | Alone | Without it | Change [95% interval by database] | Databases that drop |
|---|---|---|---|---|
| Execution | 0.778 | 0.830 | −0.045 [−0.064, −0.031] | 11 / 11 |
| Agreement | 0.792 | 0.853 | −0.022 [−0.031, −0.012] | 9 / 11 |
| Confidence | 0.780 | 0.869 | −0.005 [−0.017, +0.005] | 6 / 11 |
| SQL structure | 0.713 | 0.870 | −0.005 [−0.010, −0.000] | 9 / 11 |
| Question–SQL fit | 0.667 | 0.881 | +0.006 [+0.001, +0.012] | 2 / 11 |

Execution and agreement clearly matter. The other three effects are too small to support a claim with 11
databases. No feature was added or removed because of this table.

**Why two runs differ.** Run times are features and change on every execution. Executing all 9,204 queries
again on the same laptop gave identical labels, but the gate moved from 31.0% coverage at 10.5% error to
28.9% at 8.4%. Differences of about two points between runs are therefore noise. In a separate study of
the random-forest gate, timing noise alone gave 31.0–33.5% coverage at 9.3–10.5% error, and other model
seeds 30.4–31.9% at 9.7–10.5% (`results/canonical/full_v2_facts/sensitivity.csv`). That is enough to account
for the earlier 30.8% at 9.7%, though the exact cause of that run's difference cannot be confirmed without
its execution files.

### Step 12 – Model sweep: eight open-weight models

The course run used one 7B model. This step asks whether newer and larger open-weight models give
better answers, and whether the gate still works for them. Everything except the model is unchanged:
the same 1,534 questions and prompt, 5 samples at temperature 0.8 plus 1 greedy query, read-only
execution on the same laptop, the same 75 features, and leave-one-database-out evaluation with the
serving threshold chosen on the 10 training databases.

**How the queries were generated.** No GPU was available, so the models ran on hosted
Tinker machines (Thinking Machines), with thinking turned off. Tinker returns token log-probabilities,
as a local server such as vLLM does, and all eight models have open weights (Apache-2.0, or MIT
for DeepSeek), so the same setup can be hosted locally. Five models were sampled through the Tinker SDK
(`--backend tinker-sdk`) and three through its OpenAI-compatible endpoint (`--backend tinker`). The
API cost of generating all 8 runs was about $29.

| Model | Total parameters | Majority vote | Any sample correct | ROC-AUC (RF) | Agreement alone | Answered at 10% target | Error | Databases over 10% |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-Coder-7B-AWQ (course run) | 7B | 53.6% | 61.7% | 0.882 | 0.772 | 31.0% | 10.5% | 5/11 |
| Qwen3.5-4B | 4.7B | 50.3% | 58.3% | 0.858 | 0.751 | 15.1% | 11.3% | 7/10 |
| Qwen3.5-9B | 9.7B | 54.4% | 63.2% | 0.864 | 0.757 | 29.6% | 10.1% | 6/11 |
| Qwen3.8-27B | 27.8B | 65.1% | 71.6% | 0.827 | 0.715 | 31.0% | 10.7% | 6/11 |
| Qwen3.6-35B-A3B | 36.0B, 3B active | 62.8% | 70.1% | 0.845 | 0.740 | 34.7% | 10.1% | 5/11 |
| Qwen4-35B-A3B | 56.8B, 3B active | 63.9% | 69.9% | 0.823 | 0.693 | 26.8% | 10.9% | 7/11 |
| gpt-oss-120b | 116.8B | 53.5% | 57.1% | 0.845 | 0.652 | 13.5% | 9.7% | 3/11 |
| Qwen3.5-397B-A17B | 403B, 17B active | 65.1% | 68.6% | 0.794 | 0.613 | 13.5% | 16.4% | 6/11 |
| DeepSeek-V4.1-Flash-1017 | 763B | 63.7% | 68.8% | 0.825 | 0.652 | 30.1% | 11.3% | 6/11 |
| **Qwen3.6-35B-A3B + Qwen3.8-27B, pooled (10 samples)** | | 65.3% | 75.6% | 0.849 | 0.787 | **46.5%** | 10.2% | 5/11 |

Qwen3.5-4B counts 10 databases because the gate served nothing on student_club. The full
table, with greedy accuracy, the 5% target and the cost per model, is in `results/models/comparison.md`.

**What the sweep shows**

1. **Accuracy stops rising at about 65%.** Qwen3.8-27B matches Qwen3.5-397B, a model about 15 times larger.
2. **Larger models are harder to gate.** Their 5 samples agree more often when they are wrong: with
   Qwen3.5-397B, 1,228 questions have all 5 samples agreeing, and 25% of those answers are wrong. For the
   7B course model it is 667 questions and 20.5%. Agreement alone ranks answers worse as the model grows
   (ROC-AUC 0.772 down to 0.613). The learned gate is better than agreement alone for every model.
3. **The threshold does not carry over for the largest model.** For Qwen3.5-397B the gate predicts 88.5%
   correct among the answers it serves, but only 83.6% are correct: 16.4% error against the 10% target.
   The worst databases are thrombosis_prediction (32%), financial (25%), formula_1 and toxicology (20%).
4. **Pooling two mid-size models helps the gate most.** Pooled, the 10 samples of Qwen3.6-35B-A3B and
   Qwen3.8-27B let the gate answer 46.5% of questions at 10.2% error, against 34.7% for the better of the
   two alone. Agreement between two different models is a stronger signal than agreement within one.
   The cost is twice the samples, and error is still above 10% on 5 databases, worst on financial (26.7%).

**The classifier picks the query (E6, as in Step 7b)**

| Run | Selection accuracy (LR) | Majority vote | Answered at 10% target | Error |
|---|---|---|---|---|
| Qwen2.5-Coder-7B (course run) | 56.8% | 53.6% | 27.7% | 10.4% |
| Qwen3.6-35B-A3B | 64.3% | 62.8% | 33.3% | 10.2% |
| Qwen3.8-27B | 66.6% | 65.1% | 34.6% | 9.8% |
| Pooled pair | 66.7% | 65.3% | 46.1% | 10.3% |

Choosing the query with the classifier adds 1–3 points over majority vote. On the pooled run it changes
115 answers: 28 wrong to right, 7 right to wrong. Pooling does not add accuracy over Qwen3.8-27B alone.

**Voting across all models.** Pooling the samples of all 8 new models (40 per question) gives 65.9% by
majority vote, although at least one sample is correct for 82.3% of questions. The three largest
models together give 64.9% (76.4% with a correct sample). The vote cannot find the correct minority
answers (`results/models/cross_model_vote.csv`).

**Adaptive compute: a negative result.** A first gate looks only at the greedy query and serves it if
it is confident enough; otherwise the 5 samples are generated and the usual gate decides. Its threshold
is chosen for the same 10% target.

| Run | Always 6 queries: answered / error | Adaptive: answered / error | Queries | Tokens saved | Databases over 10% |
|---|---|---|---|---|---|
| Qwen2.5-Coder-7B (course run) | 31.0% / 10.5% | 35.3% / 11.8% | 7,294 of 9,204 | 12% | 6/11 |
| Qwen3.8-27B | 31.0% / 10.7% | 34.2% / 11.4% | 7,589 of 9,204 | 10% | 7/11 |
| Qwen3.6-35B-A3B | 34.7% / 10.1% | 36.7% / 11.2% | 7,774 of 9,204 | 9% | 5/11 |

It saves about a tenth of the generated tokens and answers a few more questions, but its error goes
over the target every time. Two thresholds, each set for 10% on its own, do not give 10% together.

**Caveats**

- **The pool was chosen after the sweep:** the two best models that can run on one machine. It was fixed
  before the pooled run, but the choice used the sweep's results, so its gain may be slightly optimistic.
- **The confidence features differ from the course run.** New runs use the log-probabilities of the SQL
  tokens only. The course run's tokens could not be matched to its text, so it used all tokens.
- **Log-probabilities come from Tinker.** For the three endpoint models the tokens of 6–8 replies per run
  could not be joined back to the text; these are counted in `usage.jsonl` and kept.
- **One run per model.** Step 8 found that coverage and error move by about two points between runs.
- **Generation was hosted.** Speed and memory on local hardware were not measured. Run times, which are
  features, come from the same laptop for every model.

**Reproduce.** The generations, executions and feature tables of every run are in the release
[`data-model-sweep`](https://github.com/pranavkumaarofficial/cs589-project/releases/tag/data-model-sweep), one
zip per model. To skip generation, download a run and start at step 2 below (it also needs `exec-full_v2` for the
reference answers and folds):

```bash
gh release download data-model-sweep -p qwen36_35b_a3b.zip && unzip -o qwen36_35b_a3b.zip -d .
```

Generating again needs a Tinker API key in `TINKER_API_KEY`, and the SDK needs Python 3.11 or newer
(`pip install tinker jinja2`). Everything after generation runs on a laptop.

```bash
# 1. generate (hosted): SDK models, or endpoint models with --backend tinker and a :serving model id
python scripts/04_generate_candidates.py --backend tinker-sdk --model Qwen/Qwen3.6-35B-A3B --run-name qwen36_35b_a3b
# 2. execute, extract features, train, gate, E6; skips finished steps, so it can be restarted
python scripts/13_model_pipeline.py --run qwen36_35b_a3b --stage execute
python scripts/13_model_pipeline.py --run qwen36_35b_a3b --stage train --n-jobs 4
python scripts/13_model_pipeline.py --run qwen36_35b_a3b --stage extra
# 3. pool two runs (nothing is generated or executed again), then run step 2 on the pool
python scripts/17_pool_runs.py --name pool_q36_q38 --runs qwen36_35b_a3b qwen38_27b
# 4. compare, vote across models, adaptive compute
python scripts/14_compare_models.py
python scripts/15_cross_model_vote.py
python scripts/16_adaptive_compute.py --run qwen36_35b_a3b
```

`13_model_pipeline.py` logs each step to `results/models/<run>/pipeline.log`. Training a pooled run takes
about an hour on a laptop CPU.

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
| Model writes **SQL only, no explanation first** | 3–5× faster, and the confidence features measure only the SQL. Revisit if pilot accuracy is below ~40%. |
| Add a **temperature-0 "best guess"** query per question | The plain single-query baseline (Experiment 5, setup 1). Costs very little extra. |
| **Schema first** in the prompt | vLLM reuses the shared schema across questions on the same database. |

---

## 7. Repository layout

| Path | Purpose |
|---|---|
| `configs/default.yaml` | all settings |
| `data/` | dataset, generations, features, splits (not committed to git) |
| `notebooks/` | `00_colab_gpu_check` (GPU check), `01_generate_on_colab` (Step 2 on Colab) |
| `scripts/` | numbered scripts, one per pipeline step |
| `src/sqlgate/data/` | BIRD loading ✅, database folds ✅ |
| `src/sqlgate/execution/` | safe SQL execution ✅ |
| `src/sqlgate/labeling/` | answer comparison and labels ✅ |
| `src/sqlgate/generation/` | prompts ✅, model backends ✅, resumable generator ✅ |
| `src/sqlgate/selection/` | majority-vote answer selection ✅ |
| `src/sqlgate/features/` | reliability features (5 groups) ✅ |
| `src/sqlgate/models/` | classifiers, training, calibration, evaluation ✅ |
| `src/sqlgate/decision/` | serve / repair / abstain gate ✅ |
| `src/sqlgate/agent/` | repair agent and its tools (built, not evaluated) |
| `src/sqlgate/pipeline.py`, `cli.py`, `demo/` | one question end to end; the `sqlgate demo` command and its bundled data ✅ |
| `src/sqlgate/api/`, `src/sqlgate/dashboard/` | FastAPI service and Streamlit dashboard (not started) |
| `tests/` | tests (`python -m pytest -q`) |
| `results/canonical/` | the saved canonical run behind the report (committed); other `results/` folders are not |
| `report/` | report source and `CLAIMS.md` (each number with its source) |
| `.github/workflows/tests.yml` | CI: tests and the report check |

---

## License

The code is under the [MIT License](LICENSE). The demo data in `src/sqlgate/demo/data/` comes from
[BIRD](https://bird-bench.github.io/) and is shared under CC BY-SA 4.0; see
[its README](src/sqlgate/demo/data/README.md). Want to help? Start with [CONTRIBUTING.md](CONTRIBUTING.md).

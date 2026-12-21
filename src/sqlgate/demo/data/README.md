# Demo data

Built by `scripts/12_build_demo.py`. Contains all 129 questions on the `superhero` database, not a selection.

| File | What it is |
|---|---|
| `superhero.sqlite` | the database, unchanged, from the BIRD development set (2024-06-27) |
| `replay.json.gz` | the BIRD questions and hints (2025-11-06), with the queries Qwen3.6-35B-A3B and Qwen3.8-27B wrote for them (5 each, the pooled run of Step 12), their token probabilities and recorded run times |
| `labels.json` | whether the majority answer matches BIRD's reference answer; only used to show the outcome after the decision |
| `gate.npz`, `gate.json` | the reliability gate (a logistic regression), trained on the other 10 BIRD databases only |

## License

`superhero.sqlite`, `replay.json.gz` and `labels.json` come from or build on
[BIRD](https://bird-bench.github.io/) (Li et al., "Can LLM Already Serve as A Database Interface? A BIg Bench for
Large-Scale Database Grounded Text-to-SQLs", NeurIPS 2023) and are shared under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), like BIRD itself. Changes: questions of one
database selected; model outputs, run times and labels added. The MIT license of this repository covers the code,
not these files.

# Contributing

## Set up

```bash
pip install -c requirements-canonical.txt -e . pytest tokenizers   # Python 3.10
python -m pytest -q                    # tests that need the BIRD databases are skipped without them
python scripts/11_check_report.py      # the report's numbers equal the saved results
sqlgate demo
```

[docs/REPRODUCTION.md](docs/REPRODUCTION.md) (Step 1.1) explains how to get the BIRD data (1.4 GB) for the skipped tests.

## Pull requests

- One outcome per pull request. Say what changes for the user and how you checked it.
- Add a test for new behaviour. CI must pass.
- Keep research changes apart from product or documentation changes.

## Rules for experiments

- Evaluate on databases that were held out of training, tuning, calibration and thresholds.
- Never let the gold SQL, the labels or the difficulty reach a feature or a prompt.
- Fix the question and the protocol before running. Report the result whatever it is.
- Save the outputs and the command that made them. Do not overwrite `results/canonical/full_v2/`: it is the
  record behind the report. Put a new run in its own folder.
- Call the error rate a target, never a guarantee.

## Good places to start

- Connect a language model to `answer_question()` in `src/sqlgate/pipeline.py`, so `sqlgate` can answer new questions.
- Evaluate the repair agent ([docs/REPRODUCTION.md](docs/REPRODUCTION.md), Step 7). It is built, but there are no results yet.
- Measure the gate without run-time features, so that decisions do not depend on the computer.
- Test the gate on databases outside BIRD.

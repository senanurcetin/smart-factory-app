# Offline model candidate registry (manual approval only)

**Implementation:** [`analysis/model_registry.py`](../analysis/model_registry.py).
**Status:** Candidate preparation, validation, read-only comparison and an
explicit offline retraining command and a manual promote/rollback command
are implemented. Scheduled training and automatic promotion are **not**
implemented or authorized.

## Why it exists

The existing AI4I `analysis/artifacts/model.pkl` and C-MAPSS
`analysis/artifacts/rul_model.pkl` are the active checked-in deployment
artifacts. Changing either silently would invalidate the published evidence.
The registry creates a separate, immutable **local candidate copy** named
by a SHA-256 digest, with a persisted `<sha256>.json` manifest identifying
the dataset digest, evaluated UTC timestamp and held-out metrics. Re-staging
the same model bytes with different benchmark metadata fails rather than
silently rewriting evidence; validation compares the supplied manifest with
the file stored on disk.

The local candidate store under `analysis/artifacts/registry/` is ignored
by Git. The registry tests use only temporary directories with synthetic byte
strings; they **never unpickle** a model or download any dataset. The
retraining tests train on small synthetic fixtures in temporary directories.

## Explicit offline staging example

```python
from pathlib import Path
from analysis.model_registry import stage_candidate, verify_candidate

root = Path.cwd()
candidate = stage_candidate(
    root,
    "ai4i_failure",
    dataset_sha256="<64-character verified lowercase dataset SHA-256>",
    metrics={"pr_auc": 0.9019, "roc_auc": 0.9874, "f1": 0.8293},
    evaluated_at="2026-10-17T18:00:00+03:00",
)
assert verify_candidate(root, candidate) == candidate
```

This example is illustrative: **never assert a dataset digest without
independently verifying the bytes**. The caller is responsible for independently
proving that the supplied evaluation metrics belong to the exact staged model
and split; the registry validates structure/integrity, not statistical
provenance. Use the committed summary JSON files for existing benchmark
context.

Supported model families:

| `model_id` | Active source | Required candidate metric | Direction |
| --- | --- | --- | --- |
| `ai4i_failure` | `model.pkl` | `pr_auc` | Higher is better |
| `cmapss_fd001_rul` | `rul_model.pkl` | `rmse` | Lower is better |

The registry rejects unexpected paths, nonfinite/boolean metrics, invalid
hashes, missing/modified bytes, symlinks, unsupported schemas and attempts
to forge candidate approval by editing metadata.

## Offline retraining into a candidate (#50)

[`analysis/retrain_candidates.py`](../analysis/retrain_candidates.py) retrains
one model family from local files you name and stages the result. It runs only
when invoked, never downloads data, never writes the served `model.pkl` or
`rul_model.pkl`, and never promotes anything.

```bash
python -m analysis.retrain_candidates ai4i_failure --data /path/to/ai4i2020.csv
python -m analysis.retrain_candidates cmapss_fd001_rul \
  --data /path/train_FD001.txt --data /path/test_FD001.txt --data /path/RUL_FD001.txt
```

It uses the tuned hyperparameters recorded in
`docs/data/*/model-selection.json`, seed 42 and the case studies' holdout
protocol (80/20 stratified split for AI4I, the official last-cycle test rows
for FD001). The same input files and library versions produce the same
candidate hash.

Its manifests use **schema 2**, which adds a validated `provenance` record:
the seed, the installed `scikit-learn`, `numpy`, `pandas` and `joblib`
versions, the training parameters and the SHA-256 of every input file.
`dataset_sha256` is one digest over those file hashes. Schema 1 manifests
stay valid. Pass `--evaluated-at` to re-stage an identical run idempotently.

## Review gates

```python
from analysis.model_registry import assess_candidate

review = assess_candidate(root, baseline_manifest, candidate_manifest)
# review["status"] is "manual_review_required" or "rejected_no_improvement"
assert review["automatic_promotion"] is False
```

Passing the primary metric gate **does not** establish generalization,
calibration, schema compatibility or plant validity. Manual release review
must also cover the full benchmark, subgroup/failure-mode behavior,
out-of-distribution tests, model serialization compatibility and rollback
readiness.

## Manual promotion and rollback (#51)

[`analysis/model_promotion.py`](../analysis/model_promotion.py) swaps the
served file only on an explicit command:

```bash
# 1. Stage what is served now (see the staging example above), so it can
#    be the baseline and be restored.
# 2. Promote a staged candidate over that baseline.
python -m analysis.model_promotion promote ai4i_failure --candidate <sha256> --baseline <sha256>
# 3. Undo it with one command.
python -m analysis.model_promotion rollback ai4i_failure
```

A promotion is refused unless the candidate ID is a staged, verified model,
the baseline is exactly the file served now, and `assess_candidate` returns
`manual_review_required` (the candidate beats the baseline on its primary
metric). The swap is atomic and re-checked by hash. The previous model stays
in the immutable registry, and `served.json` in the model's registry folder
records `current` and `previous`. A rollback refuses if the served file was
changed by hand, and it is final: serving the candidate again needs a new
promotion. The served `model.pkl` / `rul_model.pkl` are tracked by Git, so a
promotion shows up as a working-tree change to review and commit.

## Verification

```bash
python -m unittest discover -s tests -p test_model_registry.py -v
python -m unittest discover -s tests -p test_retrain_candidates.py -v
python -m unittest discover -s tests -p test_model_promotion.py -v
ruff check analysis tests
black --check analysis tests
```

The same unit test file is listed in CircleCI `python-quality`, but the
branch is deliberately kept as a draft with `[skip ci]` commits while the
existing PR #34 Python-quality failure and the account's CircleCI quota
constraint are unresolved. Do **not** describe it as CI-green until that
suite actually runs and passes on the exact commit.

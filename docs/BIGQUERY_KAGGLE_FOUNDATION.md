# Smart Factory — Kaggle/UCI/NASA and BigQuery foundation

**Status:** Offline source inventory and SQL compilation, **not a cloud
connection, dataset upload, permission check, remote BigQuery dry run, or
validated Kaggle mirror**. No new live industrial telemetry or model
training takes place in this stage. See [issue #42](https://github.com/senanurcetin/smart-factory-app/issues/42).

## 1. Two distinct scientific sources

| Dataset | Canonical source | Purpose | Existing case-study source fingerprint |
| --- | --- | --- | --- |
| UCI AI4I 2020 | UCI DOI `10.24432/C5HS5C` | Static failure classification, 10,000 observations | `37a525b28d47dc3b5745e851b6ef2582ee5ff6d1a3112b8d2d56ca2f38b134c5` |
| NASA C-MAPSS FD001 | NASA Prognostics Center of Excellence / PHM08 | Sequential turbofan RUL regression, 20,631 training cycles | `35ec8c0ecc5d8497f18b6c11836cda7dc68471e322c7ac345677232199516d59` |

**Critical:** the two fingerprints above are from
`analysis._common.build_model_card`, which hashes
`pd.util.hash_pandas_object(df, index=True).values`. They are **not**
checksums of downloadable ZIP archives or CSVs. Do not copy them into
`archive_sha256`.

The versioned starting inventory is
[`docs/data/smart-factory-source-manifest.json`](data/smart-factory-source-manifest.json).
The AI4I archive SHA-256 is pinned (522,170 bytes, one entry, hashed by the
manual "Source archive hashes" workflow on 2026-12-21). The NASA archive
checksum and Kaggle mirror handles/versions are explicitly **pending**. License review: UCI AI4I 2020 is published under
[CC BY 4.0](https://archive.ics.uci.edu/dataset/601) (attribution required);
the NASA C-MAPSS terms are still pending (#63).

Official download hosts (checked 2026-12-21): UCI now serves the archive from
`archive.ics.uci.edu/static/public/601/`; the old `cdn.uci-ics-mlr-prod` host
presents an expired TLS certificate. NASA's repository page still links
`phm-datasets.s3.amazonaws.com`, which returned HTTP 403 to GitHub Actions. Kaggle mirrors must be independently reconciled
with official UCI/NASA data, source license and split/grain before ingestion.
A Kaggle login by itself does not identify the right dataset.

## 2. Offline source checks (no network)

```bash
python -m analysis.source_registry
python -m unittest discover -s tests -p test_source_registry.py -v
```

This prints source status only. All records initially have
`archive_checksum_pinned=false` and `cloud_ingestion_authorized=false`.
It deliberately **does not download or upload any bytes**.

Once the *actual downloaded file bytes* are independently checked and its
64-character lowercase SHA-256 recorded in the manifest, verify a local
file:

```bash
python -m analysis.source_registry --verify uci_ai4i_2020 /path/to/verified-ai4i.zip
```

An unpinned, truncated, mismatched or symlinked archive fails closed.
This checks raw **file** integrity only: it does not prove row-level
equivalence with the trained benchmark's DataFrame, model-version accuracy,
or redistribution rights. Never commit an archive, auth token or secret.

## 3. BigQuery plan (offline only)

```bash
python -m analysis.bigquery_plan --project workintech-working --location EU
python -m unittest discover -s tests -p test_bigquery_plan.py -v
```

The named project is an *example of the proposed target*, not proof of
verified IAM, billing, quota, existence or regional compatibility. Set your
own verified project/location/prefix before use. The generator prints
schema/table/view SQL as JSON. It creates **zero** datasets, tables, jobs,
queries or cloud spending. Calling it a **BigQuery dry run** would be wrong:
a provider-side dry run has **not** occurred.

Proposed two-dataset naming layout:

- `smart_factory_raw`: `ai4i_records`, `fd001_cycles`, and
  `fd001_official_test_truth`, with explicit archive/source fingerprints
  and ingestion-run IDs.
- `smart_factory_mart`: `ai4i_model_scores`,
  `fd001_model_predictions`, read-only analytical views
  `ai4i_review_queue`, `fd001_official_evaluation`,
  `ai4i_holdout_quality` and `fd001_quality_summary`.

The AI4I review view attaches latest model scores only to matching
`source_sha256` and `udi`, and removes duplicate ingestion rows.
FD001 evaluation explicitly uses each held-out engine's **last** test
cycle, joins its separate official ground-truth RUL and a labelled
prediction with the same source hash and engine ID. No AI4I heuristic RUL
is substituted for NASA regression.


The candidate `ai4i_model_scores` schema adds an explicit
`evaluation_split` field. The `ai4i_holdout_quality` view uses **only**
`evaluation_split = 'holdout'` to report held-out failure capture in the
top scored risk decile, not a training-set metric. It does not claim
calibrated probabilities or PR-AUC. `fd001_quality_summary` computes
RMSE/MAE from rows joined to the **official** last-cycle test truth only,
rather than inventing per-cycle labels.

This initial SQL schema is a **proposal, not a migration**. The loader,
file-to-field normalization, official FD001 train/test/truth alignment,
schema drift controls, row counts and validation remain to be implemented
before cloud execution.

## 4. AI4I CSV → local BigQuery JSONL staging

`analysis.ai4i_batch.prepare_ai4i_rows` accepts an **existing local**
AI4I CSV whose own file-byte SHA-256 was independently pinned. The CSV
hash is distinct from both the outer ZIP's hash and the stored pandas
DataFrame fingerprint. It validates the official 14-column schema,
unique positive UDI keys, finite numerical features, L/M/H types,
binary failure labels, exact expected row count and explicit UTC
ingestion timestamps. The expected row count defaults to **10,000**;
unit tests use only two synthetic records.

`write_new_jsonl(rows, path)` exports canonical, BigQuery-loadable
newline-delimited JSON into a local create-only file. It does not overwrite
an existing export or send data to any account. The exporter returns
`cloud_upload_performed=false` and a distinct SHA-256 digest of the
export bytes; labels are preserved and never guessed.

```bash
python -m unittest discover -s tests -p test_ai4i_batch.py -v
```

**Not implemented yet:** official AI4I ZIP extraction with a verified outer
archive, FD001 cycle/truth NDJSON export, dataset-scoped cloud loading
and provider-side byte-budget enforcement. Never treat a Kaggle mirror
as an identical scientific source without row, feature and split parity.

## 5. NASA FD001 official train/test/truth staging

`analysis.fd001_batch.prepare_fd001_batches` reads **three already
downloaded** official files: `train_FD001.txt`, `test_FD001.txt`, and
`RUL_FD001.txt`. Each file requires its own exact raw-byte SHA-256
supplied by the caller. This module neither downloads, extracts nested ZIPs
nor compares a raw-file hash to the model-card pandas fingerprint.

The parser accepts exactly 26 FD001 values per cycle (unit ID, cycle,
three operating settings, 21 sensors), rejects invalid/nonfinite readings,
duplicate/omitted cycles, gaps in sequential engine IDs and incorrect
dataset row/engine counts. Defaults enforce 20,631 training cycles and
100 training/100 test engines; the fixture tests override those counts.

The RUL truth file is a separate **one-label-per-test-engine** table
ordered by NASA's unit numbering. It is joined to each test engine's **last
recorded cycle only** in the BigQuery evaluation view. There is no
fabricated intermediate-cycle ground truth and no AI4I RUL inference here.
The local exporter writes two create-only NDJSON files with one common
**bundle fingerprint** derived from the three separately verified source
checksums; they retain the original per-file digests in the evidence
metadata. This is an offline data identity, not a validated model release.

```bash
python -m unittest discover -s tests -p test_fd001_batch.py -v
```

## 6. Offline BigQuery load preflight

`analysis.bigquery_load_guard.validate_batch_upload` validates an
already created **local** AI4I or FD001 NDJSON file against the exact
generated staging DDL, matching pinned file/source SHA-256 identities,
bounded row count and file size, uniqueness of natural keys, UTC offset
timestamps and a single `ingestion_run_id`. Only these three raw staging
tables are allowed: `ai4i_records`, `fd001_cycles`,
`fd001_official_test_truth`. An unsupported table, extra column, wrong
type, duplicate JSON field/key or conflicting provenance is rejected.

```bash
python -m unittest discover -s tests -p test_bigquery_load_guard.py -v
```

Returning `offline_preflight_pass` means **only** that local bytes and
schema were checked, not a BigQuery provider-side dry run or authorization
to load them. No Google Cloud SDK is imported or API called. It must
**never** be described as actual BigQuery ingestion or a billing guard.

## 7. NEXUSENA analytics API (historical-only)

`analysis.benchmark_snapshot.build_benchmark_snapshot` combines the
already committed AI4I and FD001 results with **matching published
model-card DataFrame SHA fingerprints**. It refuses invalid evidence,
negative RUL errors or impossible classification metrics. The endpoint
`GET /api/benchmark-snapshot` exposes this local, read-only evidence
with `data_origin=committed_offline_case_studies`,
`bigquery_dataset_connected=false`, `real_plant_telemetry=false`,
`model_training_performed=false` and an explicit historical-data
disclosure. It is **not** a BigQuery live report or a Kaggle data API.

When source evidence is invalid the endpoint returns HTTP 503 instead of
fabricating metrics or exposing local file paths. Real output from verified
cloud jobs must be a separate versioned data pathway with source lineage
and a release gate, not silently injected into this historical endpoint.

```bash
python -m unittest discover -s tests -p test_benchmark_snapshot.py -v
python -m unittest discover -s tests -p test_benchmark_snapshot_route.py -v
```

## 8. Local one-shot batch staging CLI

The stdlib-only `analysis.stage_benchmarks` module composes the strict
AI4I/FD001 readers, create-only NDJSON outputs and BigQuery staging-schema
preflights. It exits nonzero on an invalid source and does not overwrite
existing exports. It never connects to Kaggle or GCP.

The **general options must precede the dataset subcommand**. The output
directory must already exist. Provide the **actual downloaded local file
SHA-256 hashes** that you have verified externally; the example below uses
shell placeholders, **not** valid or approved fingerprints.

```bash
python -m analysis.stage_benchmarks \
  --project YOUR_VERIFIED_GCP_PROJECT \
  --location EU --run-id batch_20261017 \
  --output-dir /local/private/staging \
  ai4i --csv /local/official/ai4i2020.csv \
  --csv-sha256 YOUR_REAL_RAW_CSV_SHA256
```

```bash
python -m analysis.stage_benchmarks \
  --project YOUR_VERIFIED_GCP_PROJECT \
  --location EU --run-id batch_20261017 \
  --output-dir /local/private/staging \
  fd001 --train /local/official/train_FD001.txt \
  --test /local/official/test_FD001.txt \
  --truth /local/official/RUL_FD001.txt \
  --train-sha256 SHA256_OF_TRAIN_FILE \
  --test-sha256 SHA256_OF_TEST_FILE \
  --truth-sha256 SHA256_OF_TRUTH_FILE
```

```bash
python -m unittest discover -s tests -p test_stage_benchmarks.py -v
```

Do **not** use the same output directory for repeated dataset exports
unless the earlier artifacts are intentionally preserved. Neither local
staging nor a generated project-qualified BigQuery table name establishes
actual GCP IAM/billing permissions or dataset existence.

## 9. Optional authenticated BigQuery read-only dry runs

`analysis.bigquery_cloud_read.inspect_quality_views` supports an
**explicitly supplied**, authorized BigQuery client to verify both dataset
locations and the existence/type of the historical quality views. It sends
two provider-side **read-only dry runs**, one for AI4I holdout capture and
one for FD001 official last-cycle error. Source SHA values use bound
`STRING` query parameters; there is no arbitrary user SQL. A dry run is
rejected if it lacks a byte estimate or exceeds the maximum billable bytes
(default at most 1 GiB, never a higher user override).

A dry run uses the BigQuery API and IAM permissions but does not submit
the actual SELECT for result rows. Real SELECT execution requires BOTH
`execute=True` and the exact environment variable
`NEXUSENA_ALLOW_BQ_READONLY_EXECUTION=YES`; each executed query still uses
`QueryJobConfig.maximum_bytes_billed` and returns at most one result row.
Cloud writes, schema mutation and model training are not implemented here.

The cloud SDK is **optional**, isolated in `requirements-cloud.txt`.
The normal app, Docker build, tests and development requirements do not
import it or need access to credentials. When authorization exists:

```bash
python -m pip install -r requirements-cloud.txt
python -m unittest discover -s tests -p test_bigquery_cloud_read.py -v
```

An operator with explicitly approved Application Default Credentials can
then call `manual_cloud_preflight(project="...", source_sha256="...")`
from an authorized Python session. This makes actual **provider-side**
read-only dry-run calls; it has **not been executed in ChatGPT**, because
the BigQuery provider connector is disabled and actual target IAM/region
are unverified.

The source SHA must identify an uploaded and properly versioned source.
Dry-running a query against arbitrary existing tables is not evidence of
successful, authorized Smart Factory ingestion, official Kaggle provenance,
or license clearance.

## 10. Candidate Kaggle AI4I row/label parity

`analysis.kaggle_parity.verify_ai4i_mirror` compares an independently
pinned official UCI AI4I CSV against a distinct, locally available
candidate Kaggle CSV. It requires an explicit Kaggle owner/dataset handle
and positive version integer, verifies both files' raw-byte SHA-256,
normalizes all 14 official source fields with the same strict pipeline,
sorts by unique UDI and compares **every feature and failure-mode label**.

Reordered but otherwise identical source rows are accepted; modified
sensors, target labels, missing rows, invalid schemas or forged hashes
are rejected. A matching file hash alone does not prove a Kaggle API
dataset-version identity. The function therefore explicitly returns
`provider_dataset_version_verified=false`, even when locally supplied
`kaggle_version` is present, and **always** sets
`cloud_ingestion_authorized=false`.

```bash
python -m unittest discover -s tests -p test_kaggle_parity.py -v
```

There is **no automatic Kaggle download or license approval**. Verification
of the actual Kaggle provider version and redistribution rights remains
a separate human/provider gate.

## 11. Cloud release and cost controls

The ChatGPT session's BigQuery provider plugin is unavailable
(`DISABLED_BY_ADMIN` at discovery) and a direct Kaggle tool is not
exposed. The connector cannot be assumed operational merely because
login or account connections exist elsewhere. Do not claim that data has
been read from, copied to, or validated inside those platforms.

For the next authorized stage:

1. Confirm exact BigQuery project, dataset region and GCP billing state.
   A read-only `nexusena-bq-readonly` identity cannot load or mutate tables.
   If ingestion is approved, use a separately scoped **writer** identity,
   preferably through Workload Identity Federation/OIDC; never a committed
   service account JSON private key.
2. Independently pin Kaggle owner/dataset/version and verify licenses,
   archive hashes, official source compatibility and model-card row
   fingerprint semantics.
3. Add a bounded, idempotent *batch* loader with dry-run preflight, row-count
   assertions, canonical columns and unique source/version/run keys.
4. Require provider-side BigQuery dry runs, `maximum_bytes_billed`,
   per-query permissions, dataset-level write scope, job labels and budget
   monitoring **before** remote SQL execution. This code merely suggests a
   1 GiB maximum per future query; it does not enforce one in Google Cloud.
   The BigQuery free usage tier is not an absolute cost cap.
5. Build signed and timestamped versioned export snapshots for the Flask
   app; **do not query BigQuery per anonymous dashboard request**.
6. Run Ruff/Black, all offline tests, Chromium and container CI on the
   exact final PR head before merge, preserving the existing production
   release gates and user-approved NEXUSENA branding.

No automation, job scheduler, live plant connector, new cloud dataset, new
billing action or deployment is enabled by this documentation.

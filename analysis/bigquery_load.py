"""Manual, owner-authorized BigQuery batch load for staged Smart Factory NDJSON.

Two modes:

* ``dry-run`` (default): re-checks the staged file offline, checks that the
  planned datasets exist in the right location (or dry-runs their DDL).
  It creates, loads and bills nothing.
* ``load``: only when ``NEXUSENA_ALLOW_BQ_WRITE=YES`` is set as well. Creates the
  planned datasets, tables and views (all ``IF NOT EXISTS`` / ``OR REPLACE``),
  refuses a run ID that is already in the target table, then submits one
  batch load job (``WRITE_APPEND``) for the staged file.

Nothing here runs in normal CI or on import; the Flask app never calls it.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from analysis.bigquery_load_guard import LoadPreflightError, validate_batch_upload
from analysis.bigquery_plan import MAXIMUM_BYTES_BILLED, BigQueryPlanError, build_sql_plan

EXECUTION_ENV = "NEXUSENA_ALLOW_BQ_WRITE"
LABELS = {"app": "smartfactory", "intent": "batch_load"}


class CloudLoadError(ValueError):
    """The load is unauthorised, misconfigured, duplicated or failed."""


def _run_query(client: Any, sdk: Any, sql: str, location: str, *, dry_run: bool) -> Any:
    config = sdk.QueryJobConfig(
        dry_run=dry_run,
        use_query_cache=False,
        maximum_bytes_billed=MAXIMUM_BYTES_BILLED,
        labels=LABELS,
    )
    return client.query(sql, job_config=config, location=location)


def _existing_dataset(client: Any, project: str, name: str, location: str) -> bool:
    """True if the dataset exists in the expected location; raise if elsewhere."""
    try:
        dataset = client.get_dataset(project + "." + name)
    except Exception:
        return False
    if str(getattr(dataset, "location", "")).upper() != location.upper():
        raise CloudLoadError("Dataset " + name + " exists in another location")
    return True


def load_batch(
    client: Any,
    sdk: Any,
    *,
    project: str,
    table: str,
    ndjson_path: Path,
    expected_file_sha256: str,
    expected_source_sha256: str,
    expected_rows: int,
    prefix: str = "smart_factory",
    location: str = "EU",
    mode: str = "dry-run",
) -> dict:
    """Dry-run or execute one bounded batch load. Returns a JSON-safe report."""
    if mode not in ("dry-run", "load"):
        raise CloudLoadError("mode must be 'dry-run' or 'load'")
    if mode == "load" and os.environ.get(EXECUTION_ENV) != "YES":
        raise CloudLoadError("BigQuery writes are not enabled for this run")
    try:
        plan = build_sql_plan(project, prefix, location)
        preflight = validate_batch_upload(
            Path(ndjson_path),
            expected_file_sha256=expected_file_sha256,
            expected_source_sha256=expected_source_sha256,
            expected_rows=expected_rows,
            project=project,
            table=table,
            prefix=prefix,
            location=location,
        )
    except (BigQueryPlanError, LoadPreflightError) as exc:
        raise CloudLoadError("Offline preflight failed: " + str(exc)) from exc

    target = preflight["planned_target"]
    report = {
        "mode": mode,
        "project": project,
        "location": location,
        "target_table": target,
        "rows": preflight["rows"],
        "ingestion_run_id": preflight["ingestion_run_id"],
        "source_sha256": expected_source_sha256,
        "ddl_dry_run_bytes": [],
        "statements_executed": 0,
        "load_job_id": None,
        "rows_loaded": 0,
        "cloud_write_performed": False,
    }

    if mode == "dry-run":
        # Only dataset DDL can be dry-run before the datasets exist; table and
        # view DDL would fail on a missing dataset without proving anything.
        for step in plan["statements"]:
            if step["kind"] != "dataset_ddl":
                continue
            if _existing_dataset(client, project, step["name"], location):
                report["ddl_dry_run_bytes"].append({"name": step["name"], "bytes": 0})
                continue
            try:
                job = _run_query(client, sdk, step["sql"], location, dry_run=True)
            except Exception as exc:
                raise CloudLoadError("BigQuery dry run failed for " + step["name"]) from exc
            report["ddl_dry_run_bytes"].append(
                {"name": step["name"], "bytes": getattr(job, "total_bytes_processed", 0) or 0}
            )
        return report

    for step in plan["statements"]:
        # A dataset the owner created up front is reused, so the loader does
        # not need project-wide permission to create datasets.
        if step["kind"] == "dataset_ddl" and _existing_dataset(
            client, project, step["name"], location
        ):
            continue
        try:
            _run_query(client, sdk, step["sql"], location, dry_run=False).result()
        except Exception as exc:
            raise CloudLoadError("BigQuery DDL failed for " + step["name"]) from exc
        report["statements_executed"] += 1

    existing_sql = "SELECT COUNT(*) AS n FROM `" + target + "` WHERE ingestion_run_id = @run_id"
    config = sdk.QueryJobConfig(
        use_query_cache=False,
        maximum_bytes_billed=MAXIMUM_BYTES_BILLED,
        labels=LABELS,
        query_parameters=[
            sdk.ScalarQueryParameter("run_id", "STRING", preflight["ingestion_run_id"])
        ],
    )
    try:
        rows = list(client.query(existing_sql, job_config=config, location=location).result())
    except Exception as exc:
        raise CloudLoadError("Could not check for an earlier load of this run") from exc
    if rows and int(rows[0]["n"]) > 0:
        raise CloudLoadError("This ingestion run ID is already loaded; refusing a duplicate")

    load_config = sdk.LoadJobConfig(
        source_format=sdk.SourceFormat.NEWLINE_DELIMITED_JSON,
        write_disposition=sdk.WriteDisposition.WRITE_APPEND,
        create_disposition=sdk.CreateDisposition.CREATE_NEVER,
        ignore_unknown_values=False,
        max_bad_records=0,
        labels=LABELS,
    )
    try:
        with Path(ndjson_path).open("rb") as stream:
            job = client.load_table_from_file(
                stream, target, job_config=load_config, location=location
            )
        job.result()
    except Exception as exc:
        raise CloudLoadError("BigQuery load job failed") from exc
    loaded = getattr(job, "output_rows", None)
    if loaded != preflight["rows"]:
        raise CloudLoadError("Loaded row count does not match the staged file")
    report.update(
        load_job_id=getattr(job, "job_id", None),
        rows_loaded=loaded,
        cloud_write_performed=True,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Manual Smart Factory BigQuery batch load")
    parser.add_argument("--project", required=True)
    parser.add_argument("--location", default="EU")
    parser.add_argument("--prefix", default="smart_factory")
    parser.add_argument("--table", required=True)
    parser.add_argument("--ndjson", type=Path, required=True)
    parser.add_argument("--file-sha256", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--mode", choices=("dry-run", "load"), default="dry-run")
    args = parser.parse_args()
    try:
        from google.cloud import bigquery
    except ImportError:
        parser.exit(2, "Install requirements-cloud.txt before a BigQuery run\n")
    client = bigquery.Client(project=args.project, location=args.location)
    try:
        report = load_batch(
            client,
            bigquery,
            project=args.project,
            table=args.table,
            ndjson_path=args.ndjson,
            expected_file_sha256=args.file_sha256,
            expected_source_sha256=args.source_sha256,
            expected_rows=args.rows,
            prefix=args.prefix,
            location=args.location,
            mode=args.mode,
        )
    except CloudLoadError as exc:
        parser.exit(2, "BIGQUERY LOAD STOPPED: " + str(exc) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

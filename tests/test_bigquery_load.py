"""Manual BigQuery batch load (#65): fake client only, no SDK, no network."""

from __future__ import annotations

import csv
import hashlib
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from analysis.ai4i_batch import CSV_FIELDS
from analysis.bigquery_load import EXECUTION_ENV, CloudLoadError, load_batch
from analysis.stage_benchmarks import stage_ai4i

PROJECT = "data-analiz-490513"
STAMP = datetime(2026, 12, 21, 14, 0, tzinfo=timezone.utc)


class FakeSdk:
    class QueryJobConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class LoadJobConfig(QueryJobConfig):
        pass

    class ScalarQueryParameter:
        def __init__(self, name, kind, value):
            self.name, self.kind, self.value = name, kind, value

    class SourceFormat:
        NEWLINE_DELIMITED_JSON = "NEWLINE_DELIMITED_JSON"

    class WriteDisposition:
        WRITE_APPEND = "WRITE_APPEND"

    class CreateDisposition:
        CREATE_NEVER = "CREATE_NEVER"


class FakeJob:
    def __init__(self, rows=None, output_rows=None):
        self.total_bytes_processed = 0
        self._rows = rows or []
        self.output_rows = output_rows
        self.job_id = "job_123"

    def result(self):
        return self._rows


class FakeDataset:
    def __init__(self, location):
        self.location = location


class FakeClient:
    def __init__(self, already_loaded=0, loaded_rows=1, datasets=None):
        self.queries = []
        self.loads = []
        self.already_loaded = already_loaded
        self.loaded_rows = loaded_rows
        self.datasets = datasets or {}

    def get_dataset(self, ref):
        if ref not in self.datasets:
            raise LookupError(ref)
        return FakeDataset(self.datasets[ref])

    def query(self, sql, job_config=None, location=None):
        self.queries.append((sql, job_config, location))
        if sql.startswith("SELECT COUNT(*)"):
            return FakeJob(rows=[{"n": self.already_loaded}])
        return FakeJob()

    def load_table_from_file(self, stream, target, job_config=None, location=None):
        self.loads.append((stream.read(), target, job_config, location))
        return FakeJob(output_rows=self.loaded_rows)


class BigQueryLoadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        csv_path = root / "ai4i.csv"
        row = dict(
            zip(
                CSV_FIELDS,
                ["1", "L1234", "L", "299", "310", "1500", "40", "100"] + ["0"] * 6,
            )
        )
        with csv_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerow(row)
        self.source_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        out = root / "out"
        out.mkdir()
        staged = stage_ai4i(
            csv_path,
            self.source_sha,
            out,
            run_id="ci-test-run",
            evaluated_at=STAMP,
            project=PROJECT,
            expected_rows=1,
        )
        self.ndjson = out / "ai4i_records.jsonl"
        self.file_sha = staged["receipt"]["export_sha256"]

    def run_load(self, client, **overrides):
        args = dict(
            project=PROJECT,
            table="ai4i_records",
            ndjson_path=self.ndjson,
            expected_file_sha256=self.file_sha,
            expected_source_sha256=self.source_sha,
            expected_rows=1,
        )
        args.update(overrides)
        return load_batch(client, FakeSdk, **args)

    def test_dry_run_only_dry_runs_dataset_ddl_and_writes_nothing(self):
        client = FakeClient()
        with patch.dict(os.environ, {EXECUTION_ENV: "YES"}):
            report = self.run_load(client)
        self.assertEqual(report["mode"], "dry-run")
        self.assertFalse(report["cloud_write_performed"])
        self.assertEqual(client.loads, [])
        self.assertEqual(len(client.queries), 2)
        for sql, config, location in client.queries:
            self.assertTrue(sql.startswith("CREATE SCHEMA IF NOT EXISTS"))
            self.assertTrue(config.dry_run)
            self.assertEqual(location, "EU")
        self.assertEqual(report["target_table"], PROJECT + ".smart_factory_raw.ai4i_records")

    def test_load_requires_explicit_write_switch(self):
        with patch.dict(os.environ, {EXECUTION_ENV: ""}):
            with self.assertRaisesRegex(CloudLoadError, "not enabled"):
                self.run_load(FakeClient(), mode="load")

    def test_load_creates_schema_then_appends_once(self):
        client = FakeClient()
        with patch.dict(os.environ, {EXECUTION_ENV: "YES"}):
            report = self.run_load(client, mode="load")
        self.assertTrue(report["cloud_write_performed"])
        self.assertEqual(report["rows_loaded"], 1)
        self.assertEqual(report["statements_executed"], 11)
        self.assertTrue(all(not q[1].dry_run for q in client.queries[:11]))
        _, target, config, _ = client.loads[0]
        self.assertEqual(target, PROJECT + ".smart_factory_raw.ai4i_records")
        self.assertEqual(config.write_disposition, "WRITE_APPEND")
        self.assertEqual(config.create_disposition, "CREATE_NEVER")
        self.assertEqual(config.max_bad_records, 0)

    def test_load_refuses_a_run_id_already_in_the_table(self):
        client = FakeClient(already_loaded=1)
        with patch.dict(os.environ, {EXECUTION_ENV: "YES"}):
            with self.assertRaisesRegex(CloudLoadError, "already loaded"):
                self.run_load(client, mode="load")
        self.assertEqual(client.loads, [])

    def test_row_count_mismatch_after_load_is_reported(self):
        client = FakeClient(loaded_rows=0)
        with patch.dict(os.environ, {EXECUTION_ENV: "YES"}):
            with self.assertRaisesRegex(CloudLoadError, "row count"):
                self.run_load(client, mode="load")

    def test_existing_datasets_are_reused_not_recreated(self):
        datasets = {
            PROJECT + ".smart_factory_raw": "EU",
            PROJECT + ".smart_factory_mart": "EU",
        }
        client = FakeClient(datasets=datasets)
        report = self.run_load(client)
        self.assertEqual(client.queries, [])
        self.assertEqual(len(report["ddl_dry_run_bytes"]), 2)
        client = FakeClient(datasets=datasets)
        with patch.dict(os.environ, {EXECUTION_ENV: "YES"}):
            report = self.run_load(client, mode="load")
        self.assertEqual(report["statements_executed"], 9)
        self.assertFalse(any("CREATE SCHEMA" in q[0] for q in client.queries))

    def test_dataset_in_another_location_is_refused(self):
        client = FakeClient(datasets={PROJECT + ".smart_factory_raw": "US"})
        with self.assertRaisesRegex(CloudLoadError, "another location"):
            self.run_load(client)

    def test_tampered_file_fails_offline_before_any_cloud_call(self):
        client = FakeClient()
        with self.assertRaisesRegex(CloudLoadError, "Offline preflight failed"):
            self.run_load(client, expected_file_sha256="0" * 64)
        self.assertEqual(client.queries, [])


if __name__ == "__main__":
    unittest.main()

"""Benchmarks & Data Quality page (#62): server-rendered from committed files only."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from analysis.benchmark_snapshot import SnapshotError
from benchmarks import load_benchmarks_context
from layout import render_sidebar
from main import app

FAVICON = 'rel="icon" type="image/svg+xml" href="/static/nexusena-official-x.svg"'


class BenchmarksPageTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_page_renders_committed_metrics_and_lineage(self):
        response = self.client.get("/benchmarks")
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Benchmarks &amp; Data Quality", html)
        self.assertIn("0.902", html)  # AI4I PR-AUC 0.9019
        self.assertIn("18.1", html)  # FD001 RMSE 18.0535 cycles
        self.assertIn("UCI AI4I 2020", html)
        self.assertIn("NASA C-MAPSS FD001", html)
        self.assertIn("10,000", html)
        self.assertIn("doi:10.24432/C5HS5C", html)
        self.assertNotIn("doi:Saxena", html)
        self.assertIn("Saxena et al.", html)
        self.assertIn(FAVICON, html)
        self.assertIn('id="main-content"', html)
        self.assertIn('name="robots" content="noindex,follow"', html)

    def test_page_states_open_checks_and_no_live_claims(self):
        html = self.client.get("/benchmarks").get_data(as_text=True)
        self.assertIn("Historic offline evidence.", html)
        self.assertIn("not live factory readings", html)
        self.assertIn("Connected to a BigQuery dataset.", html)
        # NASA: archive hash and license review still open.
        self.assertEqual(html.count("> Open</span>"), 2)

    def test_context_matches_manifest_flags(self):
        context = load_benchmarks_context()
        self.assertIsNotNone(context["snapshot"])
        self.assertEqual(len(context["sources"]), 2)
        reviewed = [row["license_reviewed"] for row in context["sources"]]
        self.assertEqual(reviewed, [True, False])  # AI4I CC BY 4.0; NASA pending
        self.assertEqual([row["archive_verified"] for row in context["sources"]], [True, False])
        for row in context["sources"]:
            self.assertEqual(len(row["sha256"]), 64)

    def test_invalid_evidence_returns_503_without_metrics_or_paths(self):
        with patch(
            "benchmarks.build_benchmark_snapshot", side_effect=SnapshotError("/secret/path")
        ):
            response = self.client.get("/benchmarks")
        self.assertEqual(response.status_code, 503)
        html = response.get_data(as_text=True)
        self.assertIn("Benchmark evidence is unavailable", html)
        self.assertNotIn("/secret/path", html)
        self.assertNotIn("PR-AUC", html)

    def test_sidebar_links_page_and_marks_it_current(self):
        self.assertIn('href="/benchmarks"', self.client.get("/").get_data(as_text=True))
        sidebar = render_sidebar("benchmarks")
        self.assertIn('href="/benchmarks" class="active" aria-current="page"', sidebar)
        self.assertIn("Benchmarks &amp; Data", sidebar)


if __name__ == "__main__":
    unittest.main()

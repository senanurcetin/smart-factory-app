"""Flask blueprint for the Benchmarks & Data Quality page (`/benchmarks`).

Shows people what `/api/benchmark-snapshot` already returns as JSON: the
historic offline benchmark metrics, where each dataset comes from, which
lineage checks are done and which are still open. Everything is read from
committed files on each request; nothing here calls BigQuery, Kaggle or the
network, trains a model, or reads plant telemetry (issue #62, part of #42).
"""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, render_template_string

from analysis.benchmark_snapshot import SnapshotError, build_benchmark_snapshot
from analysis.source_registry import load_manifest
from layout import SIDEBAR_CSS, render_sidebar

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "docs" / "data" / "smart-factory-source-manifest.json"

DATASET_LABELS = {
    "uci_ai4i_2020": "UCI AI4I 2020 (failure classification)",
    "nasa_cmapss_fd001": "NASA C-MAPSS FD001 (remaining useful life)",
}

BENCHMARKS_TEMPLATE = (
    """
<!DOCTYPE html>
<html lang="en">
<head>
    <link rel="icon" type="image/svg+xml" href="/static/nexusena-official-x.svg">
    <meta name="robots" content="noindex,follow">
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Benchmarks &amp; Data Quality | NEXUSENA Smart Factory</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap&family=Space+Grotesk:wght@500;600;700" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">
    <style>"""
    + SIDEBAR_CSS
    + """
        :root {
            --bg: #0a1120;
            --panel: rgba(15, 25, 41, 0.92);
            --panel-soft: rgba(22, 37, 61, 0.92);
            --border: #223856;
            --text: #edf4ff;
            --muted: #9fb4d1;
            --accent: #4ea8ff;
            --accent-2: #8f9bff;
            --ok: #5eead4;
            --open: #fbbf24;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: 'Inter', sans-serif;
            color: var(--text);
            background:
                radial-gradient(circle at top left, rgba(96, 165, 250, 0.16), transparent 30%),
                radial-gradient(circle at bottom right, rgba(94, 234, 212, 0.12), transparent 28%),
                var(--bg);
        }
        a { color: var(--accent); }
        .page { max-width: 1000px; margin: 0 auto; margin-left: 250px; padding: 32px 20px 64px; }
        @media (max-width: 900px) { .page { margin-left: 0; padding: 20px 16px 48px; padding-top: 4.5rem; } }
        .eyebrow { color: var(--accent); font-size: 0.8rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; }
        h1, h2, h3, p { margin: 0; }
        h1 { font-size: clamp(1.8rem, 4vw, 2.6rem); line-height: 1.1; margin: 6px 0 8px; }
        .lede { color: var(--muted); font-size: 1rem; line-height: 1.6; margin-bottom: 20px; max-width: 70ch; }
        .notice {
            border: 1px solid rgba(251, 191, 36, 0.45);
            background: rgba(251, 191, 36, 0.08);
            border-radius: 14px;
            padding: 12px 16px;
            margin-bottom: 22px;
            font-size: 0.9rem;
            line-height: 1.5;
        }
        .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 20px; padding: 22px; margin-bottom: 18px; }
        .section-title { font-size: 1.1rem; font-weight: 700; margin-bottom: 6px; }
        .section-copy { color: var(--muted); font-size: 0.88rem; line-height: 1.55; margin-bottom: 16px; }
        .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; }
        .kpi { background: var(--panel-soft); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px; }
        .kpi-label { color: var(--muted); font-size: 0.8rem; }
        .kpi-value { font-family: 'Space Grotesk', sans-serif; font-size: 1.8rem; font-weight: 700; margin-top: 4px; }
        .kpi-note { color: var(--muted); font-size: 0.78rem; margin-top: 4px; line-height: 1.4; }
        .table-wrap { overflow-x: auto; }
        table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
        caption { text-align: left; color: var(--muted); font-size: 0.82rem; padding-bottom: 8px; }
        th, td { padding: 10px 8px; border-bottom: 1px solid rgba(159, 180, 209, 0.16); text-align: left; vertical-align: top; }
        thead th { color: var(--muted); font-weight: 500; }
        .mono { font-family: 'IBM Plex Mono', monospace; }
        .status { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; white-space: nowrap; }
        .status.ok { color: var(--ok); }
        .status.open { color: var(--open); }
        .flags { list-style: none; margin: 0; padding: 0; display: grid; gap: 10px; }
        .flags li { display: flex; gap: 10px; align-items: baseline; font-size: 0.92rem; line-height: 1.45; }
        .flags li .status { min-width: 5.5em; }
        @media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
    </style>
    <link rel="stylesheet" href="/static/nexusena-design.css">
    <link rel="stylesheet" href="/static/nexusena-analysis-workspace.css">
</head>
<body>
    {{ sidebar_html|safe }}
    <main class="page nexusena-workspace" id="main-content">
        <div class="eyebrow">NEXUSENA / BENCHMARK INTELLIGENCE</div>
        <h1>Benchmarks &amp; Data Quality</h1>
        <p class="lede">Offline benchmark results for the two shipped models and the lineage checks behind them, read from files committed in this repository.</p>

        {% if snapshot %}
        <p class="notice" role="note"><strong>Historic offline evidence.</strong> {{ snapshot.display_disclosure }}</p>

        <section class="panel" aria-labelledby="bench-title">
            <h2 class="section-title" id="bench-title">Benchmark results</h2>
            <p class="section-copy">Measured once on held-out data when the models were trained. They are not recomputed per visit.</p>
            <div class="kpis">
                <div class="kpi">
                    <div class="kpi-label">AI4I failure PR-AUC</div>
                    <div class="kpi-value">{{ "%.3f"|format(ai4i.pr_auc) }}</div>
                    <div class="kpi-note">ROC-AUC {{ "%.3f"|format(ai4i.roc_auc) }} on {{ "{:,}".format(ai4i.holdout_rows) }} held-out rows. Scores are rankings, not calibrated probabilities.</div>
                </div>
                <div class="kpi">
                    <div class="kpi-label">FD001 RUL error (RMSE)</div>
                    <div class="kpi-value">{{ "%.1f"|format(rul.rmse_cycles) }} <span class="kpi-label">cycles</span></div>
                    <div class="kpi-note">PHM08 score {{ "%.1f"|format(rul.phm08_score) }} on the last cycle of {{ rul.heldout_test_engines }} official test engines.</div>
                </div>
            </div>
        </section>

        <section class="panel" aria-labelledby="quality-title">
            <h2 class="section-title" id="quality-title">Data quality and lineage</h2>
            <p class="section-copy">Each model card records the hash of the exact table it was trained on, and the app checks it against the source manifest before showing any metric. Checks still open are listed as open.</p>
            <div class="table-wrap">
                <table>
                    <caption>Source lineage checks per dataset</caption>
                    <thead>
                        <tr>
                            <th scope="col">Dataset</th>
                            <th scope="col">Training rows</th>
                            <th scope="col">Training table hash</th>
                            <th scope="col">Official archive hash</th>
                            <th scope="col">License review</th>
                        </tr>
                    </thead>
                    <tbody>
                        {% for row in sources %}
                        <tr>
                            <th scope="row">{{ row.label }}<br><span class="kpi-note">{{ row.official_source }}{% if row.doi %} · <span class="mono">doi:{{ row.doi }}</span>{% elif row.citation %} · {{ row.citation }}{% endif %}</span></th>
                            <td class="mono">{{ "{:,}".format(row.rows) }}</td>
                            <td><span class="status ok"><i class="fas fa-check" aria-hidden="true"></i> Matches</span><br><span class="mono kpi-note" title="{{ row.sha256 }}">{{ row.sha256[:16] }}&hellip;</span></td>
                            <td>{% if row.archive_verified %}<span class="status ok"><i class="fas fa-check" aria-hidden="true"></i> Verified</span>{% else %}<span class="status open"><i class="fas fa-circle-exclamation" aria-hidden="true"></i> Open</span>{% endif %}</td>
                            <td>{% if row.license_reviewed %}<span class="status ok"><i class="fas fa-check" aria-hidden="true"></i> Done</span>{% else %}<span class="status open"><i class="fas fa-circle-exclamation" aria-hidden="true"></i> Open</span>{% endif %}</td>
                        </tr>
                        {% endfor %}
                    </tbody>
                </table>
            </div>
        </section>

        <section class="panel" aria-labelledby="scope-title">
            <h2 class="section-title" id="scope-title">What this page is not</h2>
            <ul class="flags">
                <li><span class="status">{{ 'Yes' if snapshot.bigquery_dataset_connected else 'No' }}</span> Connected to a BigQuery dataset.</li>
                <li><span class="status">{{ 'Yes' if snapshot.kaggle_source_version_verified else 'No' }}</span> Kaggle mirror version verified.</li>
                <li><span class="status">{{ 'Yes' if snapshot.real_plant_telemetry else 'No' }}</span> Real plant telemetry. The datasets are public and simulated.</li>
                <li><span class="status">{{ 'Yes' if snapshot.model_training_performed else 'No' }}</span> Models trained when you open this page.</li>
            </ul>
        </section>
        <p class="section-copy">The same evidence is available as JSON at <a href="/api/benchmark-snapshot" class="mono">/api/benchmark-snapshot</a>.</p>
        {% else %}
        <section class="panel" role="alert">
            <h2 class="section-title">Benchmark evidence is unavailable</h2>
            <p class="section-copy">The committed benchmark files failed their lineage checks, so no metrics are shown. Re-run the case studies and the source manifest checks.</p>
        </section>
        {% endif %}
    </main>
</body>
</html>
"""
)

benchmarks_bp = Blueprint("benchmarks", __name__)


def load_benchmarks_context(repo_root: Path = ROOT) -> dict:
    """Snapshot plus manifest rows for display, or an empty context if invalid."""
    try:
        snapshot = build_benchmark_snapshot(repo_root)
        manifest = load_manifest(Path(repo_root) / MANIFEST.relative_to(ROOT))
    except (SnapshotError, ValueError, KeyError, TypeError, OSError):
        return {"snapshot": None}
    flags = {row["id"]: row for row in snapshot["sources"]}
    sources = []
    for entry in manifest["datasets"]:
        flag = flags.get(entry["id"], {})
        citation = str(entry.get("citation") or "")
        sources.append(
            {
                "label": DATASET_LABELS.get(entry["id"], entry["id"]),
                "official_source": entry.get("official_source", ""),
                "citation": citation,
                "doi": citation if citation.startswith("10.") else None,
                "rows": entry["expected_training_rows"],
                "sha256": entry["benchmark_dataframe_sha256"],
                "archive_verified": bool(flag.get("source_archive_sha256_verified")),
                "license_reviewed": entry.get("license_reviewed") is True,
            }
        )
    return {
        "snapshot": snapshot,
        "ai4i": snapshot["benchmarks"]["ai4i_failure"],
        "rul": snapshot["benchmarks"]["cmapss_fd001_rul"],
        "sources": sources,
    }


@benchmarks_bp.route("/benchmarks")
def benchmarks_page():
    context = load_benchmarks_context()
    status = 200 if context["snapshot"] else 503
    html = render_template_string(
        BENCHMARKS_TEMPLATE, sidebar_html=render_sidebar("benchmarks"), **context
    )
    return html, status

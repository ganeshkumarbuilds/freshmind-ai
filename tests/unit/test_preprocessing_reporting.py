import json
import os
from pathlib import Path

from freshmind.preprocessing.reporting import (
    _format_manifest,
    _read_manifests,
    write_report,
)


def manifest(scope, cutoff, rows=0):
    return {
        "scope": scope,
        "cutoff": cutoff,
        "selected_date_range": {"start": "2024-03-28", "end": cutoff},
        "input_rows": rows,
        "accepted_rows": rows,
        "rejected_rows": 0,
        "warning_rows": 0,
        "series_count": 1,
        "duplicate_keys": 0,
        "duplicate_rows": 0,
        "date_gaps": 0,
        "missing_panel_days": 0,
        "hourly_rows": rows * 16,
        "runtime": {
            "runtime_seconds": 1.0,
            "peak_process_rss_bytes": 100,
            "available_ram_before_bytes": 200,
            "input_bytes": 300,
            "output_bytes": 400,
            "temporary_output_bytes": 400,
            "temporary_disk_usage_bytes": 500,
            "compression": "zstd level 6",
        },
        "output_rows": {"daily": rows, "hourly": rows * 16, "quarantine": 0},
        "output_bytes": {"daily": 100, "hourly": 200, "quarantine": 0},
        "output_sha256": {
            "daily": "daily-hash",
            "hourly": "hourly-hash",
            "quarantine": "quarantine-hash",
        },
        "missing_context_counts": {},
        "warning_counts": {},
        "reject_counts": {},
        "sales_reconciliation": {
            "source_24h": 1.0,
            "observed_24h": 1.0,
            "observed_window_daily": 0.5,
            "hourly_stockout_flags": 1,
            "daily_hourly_rows_match": True,
            "window_sales_match": True,
        },
        "configuration_fingerprint": "run-fingerprint",
        "artifact_path": "artifact/path",
    }


def write_manifest(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_manifest_selection_prefers_latest_cutoff_and_newest_tie(tmp_path):
    processed = tmp_path / "processed"
    older = processed / "sample-a" / "preprocessing-manifest.json"
    latest = processed / "sample-b" / "preprocessing-manifest.json"
    tied_newer = processed / "sample-c" / "preprocessing-manifest.json"
    hidden = processed / ".preprocess-stage-hidden" / "preprocessing-manifest.json"
    write_manifest(older, manifest("sample", "2024-04-01", rows=1))
    write_manifest(latest, manifest("sample", "2024-05-01", rows=2))
    write_manifest(tied_newer, manifest("sample", "2024-05-01", rows=3))
    write_manifest(hidden, manifest("sample", "2024-06-01", rows=999))
    os.utime(latest, (1_000_000_000, 1_000_000_000))
    os.utime(tied_newer, (1_000_000_001, 1_000_000_001))

    selected = _read_manifests(processed)

    assert len(selected) == 1
    assert selected[0]["input_rows"] == 3


def test_report_writer_handles_no_runs_and_formats_measurements(tmp_path):
    processed = tmp_path / "data" / "processed" / "freshretailnet-50k"
    target = tmp_path / "reports" / "preprocessing-report.md"
    assert write_report(tmp_path) == target
    assert "No successful preprocessing run" in target.read_text(encoding="utf-8")

    write_manifest(
        processed / "sample-run" / "preprocessing-manifest.json",
        manifest("sample", "2024-05-08", rows=4),
    )
    write_manifest(
        processed / "development-run" / "preprocessing-manifest.json",
        manifest("development", "2024-05-08", rows=8),
    )
    report = write_report(tmp_path).read_text(encoding="utf-8")

    assert report.index("### Development scope") < report.index("### Sample scope")
    assert "| Input rows | 8 |" in report
    assert (
        "| Peak temporary disk footprint (outputs + key index) | 500 bytes |" in report
    )
    assert "Daily/hourly row counts and sales/flag reconciliation: True" in report


def test_report_formatter_handles_empty_counts_and_missing_artifact_path():
    value = manifest("sample", "2024-05-08")
    value.pop("artifact_path")

    formatted = _format_manifest(value)

    assert "| `None` | 0 |" in formatted
    assert "see local manifest" in formatted


def test_report_regeneration_preserves_quality_hardening_notes(tmp_path):
    target = tmp_path / "reports" / "preprocessing-report.md"
    target.parent.mkdir(parents=True)
    target.write_text(
        "# Prior report\n\n## Phase 5.1 quality hardening\n\nMeasured checks.",
        encoding="utf-8",
    )

    write_report(tmp_path)

    assert "## Phase 5.1 quality hardening\n\nMeasured checks." in target.read_text(
        encoding="utf-8"
    )
    previous = target.read_bytes()
    write_report(tmp_path)
    assert target.read_bytes() == previous

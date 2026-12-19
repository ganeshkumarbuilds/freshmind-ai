"""Generate a sanitized, evidence-based Phase 5 execution report."""

import json
from pathlib import Path


def _read_manifests(processed_root: Path) -> list[dict]:
    manifests = []
    selected_paths = {}
    if not processed_root.exists():
        return manifests
    for path in processed_root.rglob("preprocessing-manifest.json"):
        if any(part.startswith(".") for part in path.relative_to(processed_root).parts):
            continue
        with path.open(encoding="utf-8") as stream:
            manifests.append((path, json.load(stream)))
    chosen = {}
    for path, manifest in manifests:
        key = manifest["scope"]
        current = chosen.get(key)
        modified = path.stat().st_mtime
        if (
            current is None
            or manifest["cutoff"] > current["cutoff"]
            or (
                manifest["cutoff"] == current["cutoff"]
                and modified > selected_paths[key]
            )
        ):
            chosen[key] = manifest
            selected_paths[key] = modified
    return [chosen[key] for key in sorted(chosen)]


def _format_manifest(manifest: dict) -> str:
    runtime = manifest["runtime"]
    sales = manifest["sales_reconciliation"]
    rows = manifest["output_rows"]
    sizes = manifest["output_bytes"]
    missing = manifest["missing_context_counts"] or {"None": 0}
    warnings = manifest["warning_counts"] or {"None": 0}
    rejects = manifest["reject_counts"] or {"None": 0}
    warning_table = "\n".join(
        f"| `{key}` | {value:,} |" for key, value in warnings.items()
    )
    reject_table = "\n".join(
        f"| `{key}` | {value:,} |" for key, value in rejects.items()
    )
    missing_table = "\n".join(
        f"| `{key}` | {value:,} |" for key, value in missing.items()
    )
    return f"""### {manifest["scope"].title()} scope — {manifest["selected_date_range"]["start"]} to {manifest["selected_date_range"]["end"]}

| Measure | Result |
| --- | ---: |
| Input rows | {manifest["input_rows"]:,} |
| Accepted daily rows | {manifest["accepted_rows"]:,} |
| Quarantined rows | {manifest["rejected_rows"]:,} |
| Rows with one or more warnings | {manifest["warning_rows"]:,} |
| Distinct series | {manifest["series_count"]:,} |
| Duplicate keys / affected raw rows | {manifest["duplicate_keys"]:,} / {manifest["duplicate_rows"]:,} |
| Unfilled per-series calendar gaps | {manifest["date_gaps"]:,} |
| Missing panel dates (not synthesized) | {manifest["missing_panel_days"]:,} |
| Hourly selling-window rows | {manifest["hourly_rows"]:,} |
| Runtime | {runtime["runtime_seconds"]:.3f} seconds |
| Peak process RSS | {runtime["peak_process_rss_bytes"]:,} bytes |
| Available RAM at start | {runtime["available_ram_before_bytes"]:,} bytes |
| Input / output bytes | {runtime["input_bytes"]:,} / {runtime["output_bytes"]:,} |
| Temporary staged output bytes | {runtime["temporary_output_bytes"]:,} |
| Peak temporary disk footprint (outputs + key index) | {runtime.get("temporary_disk_usage_bytes", runtime["temporary_output_bytes"]):,} bytes |
| Compression | {runtime["compression"]} |
| Daily / hourly / quarantine output rows | {rows["daily"]:,} / {rows["hourly"]:,} / {rows["quarantine"]:,} |
| Daily / hourly / quarantine output bytes | {sizes["daily"]:,} / {sizes["hourly"]:,} / {sizes["quarantine"]:,} |
| Output SHA-256 | `{manifest["output_sha256"]["daily"]}`, `{manifest["output_sha256"]["hourly"]}`, `{manifest["output_sha256"]["quarantine"]}` |

Warning counts (overlap is possible):

| Reason code | Affected accepted rows |
| --- | ---: |
{warning_table}

Quarantine reason counts (overlap is possible):

| Reason code | Affected quarantined rows |
| --- | ---: |
{reject_table}

Missing context fields retained as null:

| Field | Missing values |
| --- | ---: |
{missing_table}

Sales reconciliation:

- Daily source 24-hour total: {sales["source_24h"]:.12f}
- Derived 24-hour hourly sum: {sales["observed_24h"]:.12f}
- Derived selling-window daily total: {sales["observed_window_daily"]:.12f}
- Hourly stockout flags: {sales["hourly_stockout_flags"]:,}
- Daily/hourly row counts and sales/flag reconciliation: {sales["daily_hourly_rows_match"]}
- Preprocessing fingerprint: `{manifest["configuration_fingerprint"]}`
- Logical output fingerprint: `{manifest.get("logical_output_fingerprint", "not recorded")}`
- Artifact directory: `{manifest.get("artifact_path", "see local manifest")}`
"""


def write_report(root: Path) -> Path:
    """Write the report using only preprocessed artifacts and their manifests."""
    root = root.resolve()
    processed_root = root / "data" / "processed" / "freshretailnet-50k"
    manifests = _read_manifests(processed_root)
    sections = "\n".join(_format_manifest(item) for item in manifests)
    if not sections:
        sections = "No successful preprocessing run is available yet."
    report = f"""# Phase 5 preprocessing execution report

FreshRetailNet-50K, pinned revision `01a4be637d72261d180f14a96c3c1aec8c0c1e1e`.
This report includes only the approved development prefix and/or the 100-series seed-42 sample. No evaluation outcomes were accessed. It reports observed normalized sales; it does not estimate hidden demand, physical quantities, waste, or financial savings.

## Measured runs

{sections}

## Policy and limitations

- Rejected observations remain available in each local `quarantine.parquet`, with raw source fields and all applicable reason codes.
- Missing context is retained as null and identified by field. No imputation, clipping, winsorization, or target reconstruction is performed.
- Flagged-hour sales are preserved exactly. Stockout summaries describe completed days and are not same-day pre-close predictors.
- Calendar gaps are counted and never filled with zero-sales rows.
- Validation/calibration outcomes after the 42-day development cutoff are not read by this phase.
"""
    target = root / "reports" / "preprocessing-report.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        existing = target.read_text(encoding="utf-8")
        marker = "\n## Phase 5.1 quality hardening\n"
        marker_index = existing.find(marker)
        if marker_index >= 0:
            report = report.rstrip() + existing[marker_index:].rstrip() + "\n"
    target.write_text(report, encoding="utf-8")
    return target

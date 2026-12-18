"""Render a sanitized aggregate validation report from the local run manifest."""

import os
from pathlib import Path

from .acquisition import temporary_target
from .validation import ATOL, RTOL, WARNING_RULES


def write_report(path: Path, m: dict) -> None:
    t, e, s, sample = m["train"], m["eval_metadata"], m["split"], m["sample"]
    r = m["runtime"]["resources"]
    lines = [
        "# FreshRetailNet-50K acquisition and data quality",
        "",
        f"**{m['validation_status']}** · Generated {m['runtime']['verified_at']}. "
        "Coverage is the full training file unless a section names the evaluation keys or the sample.",
        "",
        f"Source: Dingdong-Inc, {m['dataset']} v{m['version']}, {m['license']}. Immutable revision "
        f"`{m['revision']}`. Sales are globally normalized quantities. "
        "[Dataset card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/blob/main/README.md) · "
        "[Wang et al., technical report](https://arxiv.org/abs/2505.16319)",
        "",
        "## File integrity and schema",
        "",
        "| File | Bytes | Rows | Columns | Local SHA-256 matching publisher |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for file in m["files"].values():
        lines.append(
            f"| {file['file']} | {file['bytes']:,} | {file['rows']:,} | {file['columns']} | `{file['sha256']}` |"
        )
    lines.extend(
        [
            "",
            "Both footers have the same physical and logical schema. The published field list "
            "and both files have 19 fields. The earlier count of 18 was a counting error. "
            "The card describes 32-bit elements for hours_stock_status. Both files store INT64 elements. "
            "Validation checks the pinned physical width and the binary domain separately.",
            "",
            "## Training coverage",
            "",
            f"{t['rows']:,} records cover {t['series']:,} store–product pairs, {t['stores']:,} stores, "
            f"{t['products']:,} products and {t['cities']} cities during {t['start']} through {t['end']}. "
            "The card lists 865 products and the report lists 863. Use the measured count for this release.",
            "",
            f"Duplicate keys: {t['duplicates']:,}. Within-series date reversals: {t['out_of_order']:,}. "
            f"Missing internal dates: {t['internal_gap_days']:,}. Missing dates against the full panel: "
            f"{t['missing_panel_days']:,}. Products mapped to multiple category paths: "
            f"{t['products_multiple_category_paths']:,}. Category codes with multiple parents at "
            f"successive levels: {t['category_codes_multiple_parents']}.",
            "",
            "### Fields and missing values",
            "",
            "| Field | Arrow type in pinned files | Training rows with null |",
            "| --- | --- | ---: |",
        ]
    )
    for name, dtype in m["files"]["train"]["schema"].items():
        lines.append(f"| {name} | `{dtype}` | {t['missing'][name]:,} |")
    lines.extend(
        [
            "",
            f"Null elements in length-24 sales/status lists: {t['missing_sale_elements']:,} / "
            f"{t['missing_status_elements']:,}. Null lists and malformed lengths are counted separately below.",
            "",
            "### Row-level checks",
            "",
            "Counts are affected rows per rule and can overlap. PASS means no violations. WARNING retains "
            "the observation for review. QUARANTINE excludes structurally invalid series from the "
            "development sample. ERROR blocks acceptance of a source or chronological split. Raw bytes are preserved.",
            "",
            "| Check | Affected training rows | Status |",
            "| --- | ---: | --- |",
        ]
    )
    for name, n in t["checks"].items():
        severity = "WARNING" if name in WARNING_RULES else "QUARANTINE"
        lines.append(f"| {name} | {n:,} | {severity if n else 'PASS'} |")
    lines.extend(
        [
            "",
            f"Discount observations below zero: {t['discount_below_zero']:,}. Above one: "
            f"{t['discount_above_one']:,}. Keep the source factors and investigate pricing semantics before using them.",
            "",
            "## Hourly reconciliation",
            "",
            f"On {t['stock_comparable_rows']:,} comparable days, {t['checks']['count_mismatch']:,} "
            "published counts disagree with the sum of stockout flags at indices 6 through 21. "
            "The publisher masks 1 as stockout, with 0 unflagged. "
            "[Publisher reference implementation](https://github.com/Dingdong-Inc/frn-50k-baseline/blob/main/latent_demand_recovery/exp/data/generate_data.py)",
            "",
            "| Selling-window status | Training days |",
            "| --- | ---: |",
            f"| All 16 hours unflagged | {t['fully_stocked_days']:,} |",
            f"| Partially flagged | {t['partially_stocked_days']:,} |",
            f"| All 16 hours flagged | {t['fully_flagged_days']:,} |",
            "",
            f"Positive sales in flagged hours: {t['positive_flagged_hours']:,} in the selling window "
            f"({t['positive_flagged_hours_24h']:,} across all 24 hours). Zero sales in unflagged hours: "
            f"{t['zero_unflagged_hours']:,} in the selling window ({t['zero_unflagged_hours_24h']:,} across 24 hours). "
            "The within-hour timing of depletion or replenishment is unresolved. Retain these observations.",
            "",
            f"Daily sales versus all 24 hourly sales: {t['checks']['sales_mismatch']:,} mismatches "
            f"on {t['sales_comparable_rows']:,} comparable rows. Absolute tolerance {ATOL:g} plus relative "
            f"tolerance {RTOL:g} times absolute daily sales. Maximum absolute difference "
            f"{t['max_abs_sales_difference']:.6g}. The separate 16-hour sum across training is "
            f"{t['window_sales']:,.6f} normalized units.",
            "",
            "## Evaluation boundary",
            "",
            f"Read only store_id, product_id and dt from {e['rows']:,} evaluation records dated "
            f"{e['start']} through {e['end']}. Shared pairs: {s['shared_series']:,}. Training-only: "
            f"{s['train_only']:,}. Evaluation-only: {s['eval_only']:,}. Overlapping business keys: "
            f"{s['overlapping_keys']:,}. Evaluation duplicates: {e['duplicates']:,}. Missing key IDs: "
            f"{e['invalid_key_id']:,}. Invalid dates: {e['invalid_date']:,}. Missing panel days: "
            f"{e['missing_panel_days']:,}. Suitable chronological holdout: {s['suitable']}.",
            "",
            "## Training development sample",
            "",
            f"Seed {sample['seed']}, {sample['series_count']:,} complete series, {sample['rows']:,} rows, "
            f"{sample['start']} through {sample['end']}. Exact date sets, all identifiers and hourly "
            f"list lengths checked on write. Repeated selection and byte checksum verified: "
            f"{m['repeat_sample_verified']}. Zstandard Parquet SHA-256: `{sample['sha256']}`.",
            "",
            "## Resource measurements",
            "",
            "| Measure | Observed value |",
            "| --- | ---: |",
            f"| Configured rows per batch | {r['batch_rows']:,} |",
            f"| Available RAM before validation | {r['available_ram_before_bytes']:,} bytes |",
            f"| Peak process resident memory | {r['peak_process_rss_bytes']:,} bytes |",
            f"| Free disk before / after validation and sampling | {r['free_disk_before_bytes']:,} / {r['free_disk_after_bytes']:,} bytes |",
            f"| Integrity and full scans | {r['integrity_and_scan_seconds']} s |",
            f"| Total validation and sampling | {r['validation_and_sampling_seconds']} s |",
            f"| Immutable input / compressed sample | {r['raw_bytes']:,} / {r['sample_bytes']:,} bytes |",
            f"| Largest staged sample file / disk-backed key index | {r['validation_temp_parquet_bytes']:,} / 0 bytes |",
            "",
            "Acquisition stages one file at a time on the destination volume. Its completed temporary "
            f"training file used {m['files']['train']['bytes']:,} bytes before atomic publication. "
            "Runtime measurements vary with hardware, file caches and concurrent work.",
            "",
            "## Release decision",
            "",
        ]
    )
    if m["validation_status"] in ("PASS", "WARNING"):
        lines.append(
            "Ready for Phase 4 training-data exploration with the documented warnings. "
            "Keep evaluation outcomes sealed. Physical inventory, actual lost demand and waste remain unobserved."
        )
    else:
        lines.append(
            "Review blocking errors and quarantined records before accepting the dataset for Phase 4."
        )
    with temporary_target(path) as tmp:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, path)

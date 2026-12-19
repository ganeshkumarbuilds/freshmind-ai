import hashlib
import json
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from freshmind.data.schema import SCHEMA


def source_row(
    day="2024-03-28",
    *,
    store=2,
    sales=None,
    statuses=None,
    discount=0.5,
):
    hourly_sales = [0.0] * 24 if sales is None else list(sales)
    stock_status = [0] * 24 if statuses is None else list(statuses)
    return {
        "city_id": 1,
        "store_id": store,
        "management_group_id": 3,
        "first_category_id": 4,
        "second_category_id": 5,
        "third_category_id": 6,
        "product_id": 7,
        "dt": day,
        "sale_amount": sum(hourly_sales),
        "hours_sale": hourly_sales,
        "stock_hour6_22_cnt": sum(stock_status[6:22]),
        "hours_stock_status": stock_status,
        "discount": discount,
        "holiday_flag": 0,
        "activity_flag": 0,
        "precpt": 1.0,
        "avg_temperature": 20.0,
        "avg_humidity": 70.0,
        "avg_wind_level": 1.0,
    }


def configure_synthetic_preprocessor(monkeypatch, root, rows):
    from freshmind.preprocessing import pipeline

    source = root / "synthetic-train.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    provenance = {
        "revision": "synthetic-revision",
        "input": {
            "path": source,
            "sha256": digest,
            "bytes": source.stat().st_size,
        },
        "train_path": source,
        "train_sha256": digest,
        "sample_sha256": "sample-digest",
        "sample_membership_fingerprint": "membership-fingerprint",
    }

    def verify_synthetic_inputs(*_args):
        current_digest = hashlib.sha256(source.read_bytes()).hexdigest()
        provenance["input"]["sha256"] = current_digest
        provenance["input"]["bytes"] = source.stat().st_size
        provenance["train_sha256"] = current_digest
        return provenance

    monkeypatch.setattr(pipeline, "verify_inputs", verify_synthetic_inputs)
    monkeypatch.setattr(
        pipeline,
        "settings",
        lambda _path: {"output_root": "data/processed/freshretailnet-50k"},
    )
    return pipeline, source, provenance


def run_synthetic(pipeline, root, *, batch_size=2, cutoff="2024-05-08"):
    return pipeline.preprocess(
        root,
        scope="development",
        cutoff=cutoff,
        batch_size=batch_size,
        output_dir=root / "processed",
    )


def test_synthetic_pipeline_reconciles_boundaries_warnings_and_duplicates(
    tmp_path, monkeypatch
):
    from freshmind.preprocessing.schema import DAILY_SCHEMA, HOURLY_SCHEMA

    sales = [0.0] * 24
    sales[6], sales[21], sales[22] = 2.0, 3.0, 100.0
    statuses = [0] * 24
    statuses[6] = 1
    first = source_row(sales=sales, statuses=statuses, discount=1.25)
    duplicate = deepcopy(first)
    unique = deepcopy(first)
    unique["store_id"] = 5
    invalid_date = source_row("2024-04-31", store=3)
    after_cutoff = source_row("2024-05-09", store=4)
    after_cutoff["sale_amount"] = 9999.0
    rows = [first, duplicate, unique, invalid_date, after_cutoff]
    pipeline, _source, _provenance = configure_synthetic_preprocessor(
        monkeypatch, tmp_path, rows
    )

    result = run_synthetic(pipeline, tmp_path, batch_size=10)
    output = result["artifact_directory"]
    daily = pq.read_table(f"{output}/daily.parquet")
    hourly = pq.read_table(f"{output}/hourly.parquet")
    quarantine = pq.read_table(f"{output}/quarantine.parquet")
    daily_row = daily.to_pylist()[0]

    assert daily.schema.equals(DAILY_SCHEMA, check_metadata=True)
    assert hourly.schema.equals(HOURLY_SCHEMA, check_metadata=True)
    assert result["input_rows"] == 4
    assert result["accepted_rows"] == 1
    assert result["rejected_rows"] == 3
    assert result["duplicate_keys"] == 1
    assert result["duplicate_rows"] == 2
    assert result["reject_counts"]["DUPLICATE_KEY"] == 2
    assert result["reject_counts"]["INVALID_DATE"] == 1
    assert quarantine.num_rows == 3
    assert daily_row["observed_sales_window"] == 5.0
    assert daily_row["source_sale_amount_24h"] == 105.0
    assert daily_row["stockout_hours_window"] == 1
    assert daily_row["positive_sales_flagged_hours"] == 1
    assert daily_row["warning_codes"] == [
        "FLAGGED_HOUR_WITH_POSITIVE_SALES",
        "UNUSUAL_DISCOUNT_FACTOR",
    ]
    assert daily_row["discount"] == 1.25
    assert hourly["hour"].to_pylist() == list(range(6, 22))
    assert hourly["observed_sales"].to_pylist() == [2.0, *[0.0] * 14, 3.0]
    assert hourly["is_stockout"][0].as_py() == 1
    assert hourly["observed_sales"][-1].as_py() == 3.0
    assert result["selected_date_range"] == {
        "start": "2024-03-28",
        "end": "2024-03-28",
    }


def test_pipeline_is_batch_size_independent_and_manifest_hashes_are_exact(
    tmp_path, monkeypatch
):
    rows = [
        source_row(
            (date(2024, 3, 28) + timedelta(days=index)).isoformat(),
            store=index + 1,
        )
        for index in range(3)
    ]
    pipeline_module, _source, _provenance = configure_synthetic_preprocessor(
        monkeypatch, tmp_path, rows
    )
    result_small = run_synthetic(pipeline_module, tmp_path, batch_size=1)
    small_table = pq.read_table(f"{result_small['artifact_directory']}/daily.parquet")
    result_large = pipeline_module.preprocess(
        tmp_path,
        scope="development",
        cutoff="2024-05-08",
        batch_size=10,
        output_dir=tmp_path / "other-output",
    )
    large_table = pq.read_table(f"{result_large['artifact_directory']}/daily.parquet")
    assert small_table.equals(large_table)
    assert result_small["output_sha256"] != result_large["output_sha256"]
    assert (
        result_small["logical_output_fingerprint"]
        == result_large["logical_output_fingerprint"]
    )
    repeated = run_synthetic(pipeline_module, tmp_path, batch_size=1)
    assert (
        repeated["logical_output_fingerprint"]
        == result_small["logical_output_fingerprint"]
    )
    assert repeated["output_sha256"] == result_small["output_sha256"]

    manifest_path = (
        Path(result_small["artifact_directory"]) / "preprocessing-manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["input_sha256"] == _provenance["train_sha256"]
    for name in ("daily", "hourly", "quarantine"):
        output_path = manifest_path.parent / f"{name}.parquet"
        assert (
            hashlib.sha256(output_path.read_bytes()).hexdigest()
            == manifest["output_sha256"][name]
        )
        assert (
            pq.ParquetFile(output_path).metadata.num_rows
            == manifest["output_rows"][name]
        )


def test_post_cutoff_source_changes_do_not_change_eligible_records(
    tmp_path, monkeypatch
):
    first = source_row()
    later = source_row("2024-05-09", store=3)
    pipeline_module, _source, _provenance = configure_synthetic_preprocessor(
        monkeypatch, tmp_path, [first, later]
    )
    before = run_synthetic(pipeline_module, tmp_path, batch_size=1)
    before_rows = (
        pq.read_table(f"{before['artifact_directory']}/daily.parquet")
        .drop(["source_sha256"])
        .to_pylist()
    )
    before_source_hash = before["source_sha256"]

    later_changed = source_row(
        "2024-05-09",
        store=3,
        sales=[10.0] + [0.0] * 23,
        discount=1.5,
    )
    pq.write_table(pa.Table.from_pylist([first, later_changed], schema=SCHEMA), _source)
    after = run_synthetic(pipeline_module, tmp_path, batch_size=1)
    after_rows = (
        pq.read_table(f"{after['artifact_directory']}/daily.parquet")
        .drop(["source_sha256"])
        .to_pylist()
    )

    assert before_rows == after_rows
    assert before["input_rows"] == after["input_rows"] == 1
    assert before_source_hash != after["source_sha256"]


@pytest.mark.parametrize(
    ("scope", "cutoff", "batch_size", "message"),
    [
        ("eval", "2024-05-08", 1, "scope"),
        ("development", "2024-05-09", 1, "cutoff"),
        ("development", "2024-04-31", 1, "cutoff"),
        ("development", "2024-05-08", 0, "batch_size"),
    ],
)
def test_pipeline_rejects_unsafe_scope_cutoff_and_batch_size(
    tmp_path, monkeypatch, scope, cutoff, batch_size, message
):
    from freshmind.preprocessing import pipeline

    configure_synthetic_preprocessor(monkeypatch, tmp_path, [source_row()])
    with pytest.raises(ValueError, match=message):
        pipeline.preprocess(
            tmp_path,
            scope=scope,
            cutoff=cutoff,
            batch_size=batch_size,
            output_dir=tmp_path / "processed",
        )


def test_pipeline_detects_changed_input_before_processing(tmp_path, monkeypatch):
    pipeline_module, source, provenance = configure_synthetic_preprocessor(
        monkeypatch, tmp_path, [source_row()]
    )
    original_verify = pipeline_module.verify_inputs

    def mutate_after_verification(*args):
        result = original_verify(*args)
        source.write_bytes(source.read_bytes() + b"changed")
        return result

    monkeypatch.setattr(pipeline_module, "verify_inputs", mutate_after_verification)
    with pytest.raises(ValueError, match="changed after provenance"):
        run_synthetic(pipeline_module, tmp_path)
    assert provenance["train_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
    assert not list((tmp_path / "processed").rglob("daily.parquet"))


def test_empty_cutoff_fails_and_cleans_temporary_resources(tmp_path, monkeypatch):
    from freshmind.preprocessing import pipeline

    future = source_row("2024-05-09")
    configure_synthetic_preprocessor(monkeypatch, tmp_path, [future])
    with pytest.raises(ValueError, match="No training observations"):
        run_synthetic(pipeline, tmp_path)

    assert not list((tmp_path / "processed").rglob(".preprocess-stage-*"))
    assert not list((tmp_path / "processed").rglob("keys.sqlite"))


def test_failed_rerun_preserves_previously_published_artifacts(tmp_path, monkeypatch):
    from freshmind.preprocessing import pipeline

    configure_synthetic_preprocessor(monkeypatch, tmp_path, [source_row()])
    original = run_synthetic(pipeline, tmp_path, batch_size=1)
    output_dir = Path(original["artifact_directory"])
    original_files = {
        path.name: path.read_bytes() for path in output_dir.iterdir() if path.is_file()
    }

    def fail_transform(_batch, *_args):
        raise RuntimeError("synthetic transform interruption")

    monkeypatch.setattr(pipeline, "_daily_table", fail_transform)
    with pytest.raises(RuntimeError, match="interruption"):
        run_synthetic(pipeline, tmp_path, batch_size=1)

    assert {
        path.name: path.read_bytes() for path in output_dir.iterdir() if path.is_file()
    } == original_files
    assert not list((tmp_path / "processed").rglob(".preprocess-stage-*"))


def test_corrupt_existing_output_is_detected_without_replacement(tmp_path, monkeypatch):
    from freshmind.preprocessing import pipeline

    configure_synthetic_preprocessor(monkeypatch, tmp_path, [source_row()])
    result = run_synthetic(pipeline, tmp_path, batch_size=1)
    output_dir = Path(result["artifact_directory"])
    daily = output_dir / "daily.parquet"
    daily.write_bytes(b"corrupt")
    with pytest.raises(FileExistsError, match="incomplete or differs"):
        run_synthetic(pipeline, tmp_path, batch_size=1)
    assert daily.read_bytes() == b"corrupt"


def test_duplicate_preflight_detects_conflicts_across_one_row_batches(
    tmp_path, monkeypatch
):
    from freshmind.preprocessing import pipeline

    rows = [source_row(store=1), source_row(store=2), source_row(store=1)]
    configure_synthetic_preprocessor(monkeypatch, tmp_path, rows)
    result = run_synthetic(pipeline, tmp_path, batch_size=1)

    assert result["input_rows"] == 3
    assert result["accepted_rows"] == 1
    assert result["rejected_rows"] == 2
    assert result["duplicate_keys"] == 1
    assert result["duplicate_rows"] == 2


def test_preflight_tracks_calendar_gaps_and_skips_invalid_key_material(tmp_path):
    from freshmind.preprocessing.pipeline import _preflight

    rows = [
        source_row("2024-03-28", store=1),
        source_row("2024-03-30", store=1),
        source_row("2024-03-29", store=2),
    ]
    rows.append(source_row("2024-03-29", store=3))
    rows[-1]["store_id"] = None
    source = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), source)

    result = _preflight(source, "2024-05-08", 2, tmp_path / "keys.sqlite")

    assert result["input_rows"] == 4
    assert result["series_count"] == 2
    assert result["date_gaps"] == 1
    assert result["missing_panel_days"] == 3
    assert not (tmp_path / "keys.sqlite").exists()


def test_sample_scope_rejects_incomplete_selected_prefix(tmp_path, monkeypatch):
    from freshmind.preprocessing import pipeline

    configure_synthetic_preprocessor(monkeypatch, tmp_path, [source_row()])
    with pytest.raises(ValueError, match="complete membership"):
        pipeline.preprocess(
            tmp_path,
            scope="sample",
            cutoff="2024-03-28",
            batch_size=1,
            output_dir=tmp_path / "processed",
        )
    assert not list((tmp_path / "processed").rglob(".preprocess-stage-*"))


def test_input_mutation_after_preflight_fails_and_releases_stage(tmp_path, monkeypatch):
    from freshmind.preprocessing import pipeline

    configure_synthetic_preprocessor(monkeypatch, tmp_path, [source_row()])
    original = pipeline._selected_batches

    def mutate_after_first_read(*args, **kwargs):
        yield from original(*args, **kwargs)
        if kwargs.get("columns") is not None:
            return
        source = tmp_path / "synthetic-train.parquet"
        source.write_bytes(source.read_bytes() + b"changed-after-preflight")

    monkeypatch.setattr(pipeline, "_selected_batches", mutate_after_first_read)
    with pytest.raises((ValueError, OSError)):
        run_synthetic(pipeline, tmp_path, batch_size=1)
    assert not list((tmp_path / "processed").rglob(".preprocess-stage-*"))


def test_output_schema_failure_prevents_publication_and_cleans_stage(
    tmp_path, monkeypatch
):
    from freshmind.preprocessing import pipeline

    configure_synthetic_preprocessor(monkeypatch, tmp_path, [source_row()])
    original = pipeline.pq.read_schema

    def wrong_daily_schema(path):
        if Path(path).name == "daily.parquet":
            return SCHEMA
        return original(path)

    monkeypatch.setattr(pipeline.pq, "read_schema", wrong_daily_schema)
    with pytest.raises(ValueError, match="schema verification failed"):
        run_synthetic(pipeline, tmp_path, batch_size=1)

    assert not list((tmp_path / "processed").rglob("daily.parquet"))
    assert not list((tmp_path / "processed").rglob(".preprocess-stage-*"))


@pytest.mark.parametrize("fallback", [False, True])
def test_window_sales_guard_reconciles_actual_hourly_output(
    tmp_path, monkeypatch, fallback
):
    from freshmind.preprocessing import pipeline

    rows = [source_row()]
    if fallback:
        rows.append(source_row("2024-04-31", store=9))
    configure_synthetic_preprocessor(monkeypatch, tmp_path, rows)

    def alter_hourly_sales(table):
        sales = table["observed_sales"].to_numpy(zero_copy_only=False).copy()
        sales[0] += 1.0
        return table.set_column(
            table.schema.get_field_index("observed_sales"),
            table.schema.field("observed_sales"),
            pa.array(sales, type=pa.float64()),
        )

    if fallback:
        original = pipeline._hourly_table

        def altered_row_transform(rows):
            return alter_hourly_sales(original(rows))

        monkeypatch.setattr(pipeline, "_hourly_table", altered_row_transform)
    else:
        original = pipeline._hourly_table_batch

        def altered_batch_transform(batch):
            return alter_hourly_sales(original(batch))

        monkeypatch.setattr(pipeline, "_hourly_table_batch", altered_batch_transform)

    with pytest.raises(ValueError, match="selling-window sales differ"):
        pipeline.preprocess(
            tmp_path,
            scope="development",
            cutoff="2024-05-08",
            batch_size=10,
            output_dir=tmp_path / "processed",
        )
    assert not list((tmp_path / "processed").rglob(".preprocess-stage-*"))


def test_interrupted_atomic_publish_leaves_no_partial_destination(
    tmp_path, monkeypatch
):
    from freshmind.preprocessing import pipeline

    configure_synthetic_preprocessor(monkeypatch, tmp_path, [source_row()])

    def interrupt_replace(*_args):
        raise OSError("simulated atomic publication interruption")

    monkeypatch.setattr(pipeline.os, "replace", interrupt_replace)
    with pytest.raises(OSError, match="publication interruption"):
        run_synthetic(pipeline, tmp_path, batch_size=1)

    assert not list((tmp_path / "processed").rglob("preprocessing-manifest.json"))
    assert not list((tmp_path / "processed").rglob(".preprocess-stage-*"))


def test_git_state_reports_repository_and_explicit_unavailable(monkeypatch, tmp_path):
    import subprocess

    from freshmind.preprocessing import pipeline

    root = Path(__file__).resolve().parents[2]
    assert pipeline._git_state(root)["revision"]

    def unavailable(*_args, **_kwargs):
        raise FileNotFoundError("git unavailable")

    monkeypatch.setattr(subprocess, "check_output", unavailable)
    assert pipeline._git_state(tmp_path) == {"revision": None, "dirty": None}

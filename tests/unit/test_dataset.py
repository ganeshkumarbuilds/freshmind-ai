from datetime import date, timedelta

import pytest


def records(count=3):
    rows = []
    for i in range(count):
        row = dict.fromkeys(
            (
                "city_id",
                "store_id",
                "management_group_id",
                "first_category_id",
                "second_category_id",
                "third_category_id",
                "product_id",
            ),
            1,
        )
        row.update(
            dt=(date(2024, 3, 1) + timedelta(days=i)).isoformat(),
            sale_amount=2.0,
            hours_sale=[0.0] * 6 + [2.0] + [0.0] * 17,
            hours_stock_status=[0] * 6 + [1] + [0] * 17,
            stock_hour6_22_cnt=1,
            holiday_flag=0,
            activity_flag=0,
            discount=1.0,
            precpt=0.0,
            avg_temperature=12.0,
            avg_humidity=70.0,
            avg_wind_level=1.0,
        )
        rows.append(row)
    return rows


def table(rows):
    import pyarrow as pa

    from freshmind.data.schema import SCHEMA

    return pa.Table.from_pylist(rows, schema=SCHEMA)


def audit(rows, tmp_path):
    import pyarrow.parquet as pq

    from freshmind.data.validation import audit_train

    path = tmp_path / "train.parquet"
    pq.write_table(table(rows), path, row_group_size=2)
    return audit_train(path, batch_size=1)


def test_schema_contract():
    import pyarrow as pa

    from freshmind.data.schema import check_schema

    schema = table(records()).schema
    check_schema(schema)
    for changed in (
        schema.remove(0),
        schema.append(pa.field("surprise", pa.string())),
        schema.set(0, pa.field("city_id", pa.float64())),
    ):
        with pytest.raises(ValueError):
            check_schema(changed)


@pytest.mark.parametrize(
    ("change", "issue"),
    [
        ({"city_id": None}, "invalid_identifier"),
        ({"product_id": -1}, "invalid_identifier"),
        ({"dt": "2024-02-30"}, "invalid_date"),
        ({"dt": "20240301"}, "invalid_date"),
        ({"sale_amount": -1.0}, "negative_sales"),
        ({"discount": float("inf")}, "nonfinite"),
        ({"avg_temperature": float("nan")}, "nonfinite"),
        ({"hours_sale": [0.0]}, "sales_length"),
        ({"hours_stock_status": [0]}, "status_length"),
        ({"hours_stock_status": [2] * 24}, "stock_indicator"),
        ({"stock_hour6_22_cnt": 17}, "stock_count"),
        ({"stock_hour6_22_cnt": 0}, "count_mismatch"),
        ({"sale_amount": 3.0}, "sales_mismatch"),
        ({"holiday_flag": 3}, "binary_flag"),
        ({"hours_sale": [None] * 24}, "missing_hourly"),
        ({"discount": -0.5}, "discount_range"),
    ],
)
def test_training_defects(tmp_path, change, issue):
    rows = records(1)
    rows[0].update(change)
    result, _ = audit(rows, tmp_path)
    assert result["checks"][issue] == 1


def test_cross_batch_keys_and_reconciliation(tmp_path):
    rows = records(3)
    result, _ = audit([rows[2], rows[0], rows[0]], tmp_path)
    assert result["duplicates"] == 1
    assert result["out_of_order"] == 1
    assert result["internal_gap_days"] == 1
    assert result["checks"]["count_mismatch"] == 0
    assert result["checks"]["sales_mismatch"] == 0
    assert result["window_sales"] == 6
    assert result["positive_flagged_hours"] == 3
    assert result["zero_unflagged_hours"] == 45


def test_eval_projection_and_overlap(tmp_path):
    from freshmind.data.validation import audit_eval, compare_splits

    class RestrictedReader:
        def iter_batches(self, *, batch_size, columns, use_threads):
            assert columns == ["store_id", "product_id", "dt"]
            return table(records(1)).select(columns).to_batches()

    _, train = audit(records(2), tmp_path)
    _, evaluation = audit_eval(RestrictedReader(), 1)
    split = compare_splits(train, evaluation)
    assert split["overlapping_keys"] == 1
    assert split["shared_series"] == 1
    assert not split["suitable"]


def test_sample_membership_requires_complete_valid_series(tmp_path):
    from freshmind.data.sampling import select_series

    rows = records(3)
    rows += [dict(row, product_id=2) for row in records(3)]
    rows += [dict(row, product_id=3) for row in records(2)]
    rows += [dict(row, product_id=4, hours_sale=[]) for row in records(3)]
    _, keys = audit(rows, tmp_path)
    assert set(select_series(keys, 2, 42)) == {(1, 1), (1, 2)}
    assert select_series(keys, 1, 42) == select_series(
        dict(reversed(keys.items())), 1, 42
    )
    with pytest.raises(ValueError):
        select_series(keys, 3, 42)


def test_small_pipeline_records_provenance_without_eval_labels(tmp_path):
    import json

    import pyarrow.parquet as pq

    from freshmind.data.acquisition import sha256, write_json
    from freshmind.data.pipeline import validate
    from freshmind.data.report import write_report

    config = dict(
        name="Fixture",
        version="test",
        repository="fixture",
        revision="revision",
        license="fixture",
        seed=42,
        sample_count=1,
        raw_root=str(tmp_path / "raw"),
        interim_root=str(tmp_path / "interim"),
        files={},
    )
    source = tmp_path / "raw" / "revision"
    source.mkdir(parents=True)
    for split, rows in (
        ("train", records(3)),
        ("eval", [dict(records(1)[0], dt="2024-03-04", sale_amount=-123456789.0)]),
    ):
        path = source / f"{split}.parquet"
        pq.write_table(table(rows), path)
        config["files"][split] = dict(
            path=path.name,
            size=path.stat().st_size,
            rows=len(rows),
            sha256=sha256(path),
        )
        write_json(
            path.with_suffix(".json"),
            dict(revision="revision", downloaded_at="fixture", result="reused"),
        )
    report = validate(config, batch_size=1, repeat_sample=True)
    assert report["repeat_sample_verified"]
    assert report["sample"]["rows"] == 3 and report["split"]["suitable"]
    assert (
        report["files"]["train"]["physical_schema"]
        == report["files"]["eval"]["physical_schema"]
    )
    manifest = (tmp_path / "interim" / "revision" / "dataset-manifest.json").read_text()
    assert "-123456789" not in manifest and str(tmp_path) not in manifest
    assert json.loads(manifest)["sample"]["sha256"] == report["sample"]["sha256"]
    write_report(tmp_path / "report.md", report)
    assert "Evaluation boundary" in (tmp_path / "report.md").read_text(encoding="utf-8")
    (source / "train.parquet").write_bytes(b"corrupt fixture")
    with pytest.raises(ValueError, match="Integrity"):
        validate(config, batch_size=1)

from copy import deepcopy

import pytest


def record():
    row = {
        "city_id": 1,
        "store_id": 2,
        "management_group_id": 3,
        "first_category_id": 4,
        "second_category_id": 5,
        "third_category_id": 6,
        "product_id": 7,
        "dt": "2024-03-28",
        "sale_amount": 5.0,
        "hours_sale": [0.0] * 24,
        "stock_hour6_22_cnt": 1,
        "hours_stock_status": [0] * 24,
        "discount": 1.08,
        "holiday_flag": 0,
        "activity_flag": 0,
        "precpt": 1.0,
        "avg_temperature": 20.0,
        "avg_humidity": 70.0,
        "avg_wind_level": 1.0,
    }
    row["hours_sale"][6] = 2.0
    row["hours_sale"][9] = 3.0
    row["hours_stock_status"][6] = 1
    return row


def test_valid_row_retains_sales_and_emits_advisory_codes():
    from freshmind.preprocessing.rules import classify_record

    row = record()
    row["avg_temperature"] = None
    classification = classify_record(row)

    assert classification.reject_codes == ()
    assert classification.warning_codes == (
        "FLAGGED_HOUR_WITH_POSITIVE_SALES",
        "MISSING_CONTEXT",
        "UNUSUAL_DISCOUNT_FACTOR",
    )


def test_structural_errors_are_rejected_with_stable_codes():
    from freshmind.preprocessing.rules import classify_record

    row = record()
    row["dt"] = "2024-02-30"
    row["hours_sale"] = [0.0]
    row["stock_hour6_22_cnt"] = 0
    classification = classify_record(row)
    malformed_statuses = record()
    malformed_statuses["hours_stock_status"] = [0]

    assert "INVALID_DATE" in classification.reject_codes
    assert "MALFORMED_HOURLY_ARRAY" in classification.reject_codes
    assert "STOCKOUT_COUNT_MISMATCH" in classification.reject_codes
    assert "MALFORMED_HOURLY_ARRAY" in classify_record(malformed_statuses).reject_codes


def test_negative_and_nonfinite_sales_are_rejected():
    from freshmind.preprocessing.rules import classify_record

    negative = record()
    negative["hours_sale"][6] = -1.0
    nonfinite = record()
    nonfinite["sale_amount"] = float("inf")

    assert "NEGATIVE_SALES" in classify_record(negative).reject_codes
    assert "NONFINITE_SALES" in classify_record(nonfinite).reject_codes


def test_stockout_count_and_sales_totals_are_checked():
    from freshmind.preprocessing.rules import classify_record

    count_mismatch = record()
    count_mismatch["stock_hour6_22_cnt"] = 2
    sales_mismatch = record()
    sales_mismatch["sale_amount"] = 99.0

    assert "STOCKOUT_COUNT_MISMATCH" in classify_record(count_mismatch).reject_codes
    assert "SALES_TOTAL_MISMATCH" in classify_record(sales_mismatch).reject_codes


def test_daily_and_hourly_transforms_keep_observed_flagged_sales():
    from freshmind.preprocessing.transforms import build_daily_record, expand_hourly

    row = record()
    original = deepcopy(row)
    daily = build_daily_record(row, "revision")
    hourly = expand_hourly(row)

    assert daily["source_sale_amount_24h"] == 5.0
    assert daily["observed_sales_24h"] == 5.0
    assert daily["observed_sales_window"] == 5.0
    assert daily["stockout_hours_window"] == 1
    assert daily["unflagged_hours_window"] == 15
    assert daily["stockout_fraction_window"] == 1 / 16
    assert daily["positive_sales_flagged_hours"] == 1
    assert daily["zero_sales_unflagged_hours"] == 14
    assert daily["stockout_state"] == "partial"
    assert "UNUSUAL_DISCOUNT_FACTOR" in daily["warning_codes"]
    assert len(hourly) == 16
    assert hourly[0]["hour"] == 6 and hourly[-1]["hour"] == 21
    assert hourly[0]["is_stockout"] == 1
    assert hourly[0]["observed_sales"] == 2.0
    assert row == original


def test_valid_extreme_sales_and_above_one_discount_are_not_clipped():
    from freshmind.preprocessing.rules import classify_record
    from freshmind.preprocessing.transforms import build_daily_record

    row = record()
    row["hours_sale"][6] = 1000000.125
    row["sale_amount"] = 1000003.125

    assert classify_record(row).reject_codes == ()
    assert build_daily_record(row, "revision")["observed_sales_window"] == 1000003.125


def test_missing_hourly_values_and_invalid_stockout_flags_are_rejected():
    from freshmind.preprocessing.rules import classify_record

    missing = record()
    missing["hours_sale"][8] = None
    invalid_flag = record()
    invalid_flag["hours_stock_status"][8] = 2

    assert "MISSING_HOURLY_VALUE" in classify_record(missing).reject_codes
    assert "INVALID_STOCKOUT_FLAG" in classify_record(invalid_flag).reject_codes


def test_missing_source_columns_are_reported_without_key_errors():
    from freshmind.preprocessing.rules import classify_record

    assert classify_record({"store_id": 1}).reject_codes == ("MISSING_REQUIRED_COLUMN",)


def test_genuine_zero_sales_remain_zero_without_imputation():
    from freshmind.preprocessing.rules import classify_record
    from freshmind.preprocessing.transforms import build_daily_record

    row = record()
    row["sale_amount"] = 0.0
    row["hours_sale"] = [0.0] * 24
    row["stock_hour6_22_cnt"] = 0
    row["hours_stock_status"] = [0] * 24

    assert classify_record(row).reject_codes == ()
    assert build_daily_record(row, "revision")["observed_sales_window"] == 0.0


def test_duplicate_conflicts_quarantine_every_occurrence():
    from freshmind.preprocessing.pipeline import partition_records

    first, second = record(), record()
    second["sale_amount"] = 6.0
    accepted, rejected, outcomes = partition_records(
        [first, second], {(2, 7, "2024-03-28")}
    )

    assert accepted == []
    assert len(rejected) == 2
    assert all("DUPLICATE_KEY" in item["reason_codes"] for item in rejected)
    assert "SALES_TOTAL_MISMATCH" in rejected[1]["reason_codes"]
    assert outcomes[0][0] is None and outcomes[1][0] is None


def test_duplicate_keys_are_marked_for_every_occurrence():
    from freshmind.preprocessing.quality import duplicate_business_keys

    first, second = record(), record()
    second["sale_amount"] = 6.0
    duplicates = duplicate_business_keys([[first], [second]])

    assert duplicates == {(2, 7, "2024-03-28")}


def test_empty_source_key_scan_is_explicit_and_produces_no_fake_series(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from freshmind.data.schema import SCHEMA
    from freshmind.preprocessing.pipeline import _preflight

    source = tmp_path / "empty.parquet"
    pq.write_table(pa.Table.from_pylist([], schema=SCHEMA), source)
    result = _preflight(source, "2024-05-08", 10, tmp_path / "keys.sqlite")

    assert result["input_rows"] == 0
    assert result["series_count"] == 0
    assert result["date_gaps"] == 0
    assert not (tmp_path / "keys.sqlite").exists()


def test_hourly_arrow_batch_preserves_values_and_hour_order():
    from freshmind.preprocessing.pipeline import _hourly_table

    table = _hourly_table([record()])

    assert table.num_rows == 16
    assert table["hour"].to_pylist() == list(range(6, 22))
    assert table["observed_sales"][0].as_py() == 2.0
    assert table["observed_sales"][3].as_py() == 3.0
    assert table["is_stockout"][0].as_py() == 1


def test_vectorized_arrow_transforms_match_hand_checked_row_transform():
    import pyarrow as pa

    from freshmind.data.schema import SCHEMA
    from freshmind.preprocessing.pipeline import (
        _batch_invalid_mask,
        _daily_table,
        _hourly_table_batch,
    )
    from freshmind.preprocessing.transforms import build_daily_record

    row = record()
    batch = pa.Table.from_pylist([row], schema=SCHEMA).to_batches()[0]
    daily, metrics = _daily_table(batch, "revision", "source-hash")
    hourly = _hourly_table_batch(batch)
    expected = build_daily_record(row, "revision", "source-hash")

    assert not _batch_invalid_mask(batch).any()
    assert (
        daily.to_pylist()[0]["observed_sales_window"]
        == expected["observed_sales_window"]
    )
    assert daily.to_pylist()[0]["stockout_state"] == "partial"
    assert daily.to_pylist()[0]["warning_codes"] == expected["warning_codes"]
    assert hourly["observed_sales"].to_pylist()[0] == 2.0
    assert metrics["source_sales_24h"] == 5.0


def test_failed_republication_preserves_existing_artifact_bytes(tmp_path):
    import hashlib
    import json

    import pytest

    from freshmind.preprocessing.pipeline import _publish

    stage = tmp_path / "stage"
    destination = tmp_path / "published"
    stage.mkdir()
    destination.mkdir()
    expected = hashlib.sha256(b"valid-output").hexdigest()
    (destination / "daily.parquet").write_bytes(b"corrupted-output")
    (destination / "preprocessing-manifest.json").write_text(
        json.dumps({"output_sha256": {"daily": expected}}), encoding="utf-8"
    )

    with pytest.raises(FileExistsError, match="incomplete or differs"):
        _publish(stage, destination, {"daily": expected})

    assert (destination / "daily.parquet").read_bytes() == b"corrupted-output"


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("store_id", -1, "INVALID_IDENTIFIER"),
        ("dt", "20240328", "INVALID_DATE"),
        ("dt", None, "INVALID_DATE"),
        ("sale_amount", None, "MISSING_SALES"),
        ("sale_amount", -1.0, "NEGATIVE_SALES"),
        ("stock_hour6_22_cnt", None, "MISSING_STOCKOUT_COUNT"),
        ("stock_hour6_22_cnt", 17, "INVALID_STOCKOUT_COUNT"),
        ("stock_hour6_22_cnt", 1.5, "INVALID_STOCKOUT_COUNT"),
        ("holiday_flag", 2, "INVALID_CONTEXT_FLAG"),
        ("discount", float("inf"), "NONFINITE_VALUE"),
        ("discount", "unknown", "NONFINITE_VALUE"),
        ("precpt", "unknown", "INVALID_CONTEXT_VALUE"),
    ],
)
def test_scalar_boundaries_have_stable_classifications(field, value, code):
    from freshmind.preprocessing.rules import classify_record

    row = record()
    row[field] = value

    assert code in classify_record(row).reject_codes


@pytest.mark.parametrize(
    ("column", "index", "value", "code"),
    [
        ("hours_sale", 8, float("nan"), "NONFINITE_SALES"),
        ("hours_sale", 8, -0.5, "NEGATIVE_SALES"),
        ("hours_stock_status", 8, None, "MISSING_HOURLY_VALUE"),
        ("hours_stock_status", 8, 2, "INVALID_STOCKOUT_FLAG"),
    ],
)
def test_hourly_value_boundaries_are_rejected(column, index, value, code):
    from freshmind.preprocessing.rules import classify_record

    row = record()
    row[column][index] = value

    assert code in classify_record(row).reject_codes


def test_missing_context_and_nonfinite_weather_are_classified_without_repair():
    from freshmind.preprocessing.rules import classify_record

    row = record()
    row["sale_amount"] = 0.0
    row["hours_sale"] = [0.0] * 24
    row["hours_stock_status"] = [0] * 24
    row["stock_hour6_22_cnt"] = 0
    row["discount"] = 0.5
    row["holiday_flag"] = None
    row["activity_flag"] = None
    row["avg_temperature"] = float("nan")

    classification = classify_record(row)

    assert classification.reject_codes == ()
    assert classification.warning_codes == ("MISSING_CONTEXT",)
    assert classification.missing_context_fields == (
        "activity_flag",
        "avg_temperature",
        "holiday_flag",
    )


def test_date_and_context_missing_values_keep_all_applicable_reasons():
    from freshmind.preprocessing.rules import classify_record

    row = record()
    row["dt"] = "2024-02-30"
    row["hours_sale"][8] = None
    row["stock_hour6_22_cnt"] = 20
    row["holiday_flag"] = 2
    row["discount"] = None

    classification = classify_record(row)

    assert classification.reject_codes == (
        "INVALID_CONTEXT_FLAG",
        "INVALID_DATE",
        "INVALID_STOCKOUT_COUNT",
        "MISSING_HOURLY_VALUE",
    )
    assert classification.warning_codes == ("MISSING_CONTEXT",)
    assert "discount" in classification.missing_context_fields


@pytest.mark.parametrize(
    ("flags", "expected_state", "fully_unflagged", "fully_flagged", "zero_unflagged"),
    [
        ([0] * 24, "none", True, False, 16),
        ([*([0] * 6), *([1] * 16), *([0] * 2)], "full", False, True, 0),
    ],
)
def test_daily_transform_handles_unflagged_and_fully_flagged_days(
    flags, expected_state, fully_unflagged, fully_flagged, zero_unflagged
):
    from freshmind.preprocessing.transforms import build_daily_record

    row = record()
    row["hours_sale"] = [0.0] * 24
    row["sale_amount"] = 0.0
    row["hours_stock_status"] = flags
    row["stock_hour6_22_cnt"] = sum(flags[6:22])

    transformed = build_daily_record(row, "revision")

    assert transformed["stockout_state"] == expected_state
    assert transformed["fully_unflagged_window"] is fully_unflagged
    assert transformed["fully_flagged_window"] is fully_flagged
    assert transformed["observed_sales_zero"]
    assert transformed["zero_sales_unflagged_hours"] == zero_unflagged


def test_daily_transform_normalizes_missing_and_nonfinite_context():
    from freshmind.preprocessing.transforms import build_daily_record

    row = record()
    row["discount"] = None
    row["holiday_flag"] = None
    row["activity_flag"] = None
    row["precpt"] = float("nan")

    transformed = build_daily_record(row, "revision")

    assert transformed["missing_context"]
    assert transformed["missing_context_fields"] == [
        "activity_flag",
        "discount",
        "holiday_flag",
        "precpt",
    ]
    assert transformed["precpt"] is None
    assert transformed["discount"] is None
    assert "MISSING_CONTEXT" in transformed["warning_codes"]


def test_duplicate_key_quality_filter_ignores_invalid_keys_and_dates():
    from freshmind.preprocessing.quality import duplicate_business_keys

    invalid_id = record()
    invalid_id["store_id"] = -1
    invalid_date = record()
    invalid_date["dt"] = "2024-02-30"
    noncanonical_date = record()
    noncanonical_date["dt"] = "20240328"

    assert (
        duplicate_business_keys([[invalid_id, invalid_date, noncanonical_date]])
        == set()
    )

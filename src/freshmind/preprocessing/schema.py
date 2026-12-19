"""Versioned Arrow contracts for preprocessed FreshRetailNet observations."""

import pyarrow as pa

from freshmind.data.schema import SCHEMA as RAW_SCHEMA

SCHEMA_VERSION = "1.0"
POLICY_VERSION = "1.0"

_DAILY_SCHEMA = pa.schema(
    [
        ("city_id", pa.int64()),
        ("store_id", pa.int64()),
        ("management_group_id", pa.int64()),
        ("first_category_id", pa.int64()),
        ("second_category_id", pa.int64()),
        ("third_category_id", pa.int64()),
        ("product_id", pa.int64()),
        ("local_date", pa.date32()),
        ("source_sale_amount_24h", pa.float64()),
        ("observed_sales_24h", pa.float64()),
        ("observed_sales_window", pa.float64()),
        ("stockout_hours_publisher", pa.int8()),
        ("stockout_hours_window", pa.int8()),
        ("unflagged_hours_window", pa.int8()),
        ("stockout_fraction_window", pa.float64()),
        ("has_stockout", pa.bool_()),
        ("stockout_state", pa.string()),
        ("fully_unflagged_window", pa.bool_()),
        ("fully_flagged_window", pa.bool_()),
        ("observed_sales_zero", pa.bool_()),
        ("positive_sales_flagged_hours", pa.int8()),
        ("zero_sales_unflagged_hours", pa.int8()),
        ("discount", pa.float64()),
        ("holiday_flag", pa.int32()),
        ("activity_flag", pa.int32()),
        ("precpt", pa.float64()),
        ("avg_temperature", pa.float64()),
        ("avg_humidity", pa.float64()),
        ("avg_wind_level", pa.float64()),
        ("missing_context", pa.bool_()),
        ("missing_context_fields", pa.list_(pa.field("element", pa.string()))),
        ("warning_codes", pa.list_(pa.field("element", pa.string()))),
        ("source_revision", pa.string()),
        ("source_sha256", pa.string()),
        ("schema_version", pa.string()),
        ("policy_version", pa.string()),
    ],
    metadata={
        b"freshmind.schema_version": SCHEMA_VERSION.encode(),
        b"freshmind.policy_version": POLICY_VERSION.encode(),
    },
)

_NULLABLE_DAILY_FIELDS = {
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
}
DAILY_SCHEMA = pa.schema(
    [
        pa.field(
            field.name,
            field.type,
            nullable=field.name in _NULLABLE_DAILY_FIELDS,
            metadata=field.metadata,
        )
        for field in _DAILY_SCHEMA
    ],
    metadata=_DAILY_SCHEMA.metadata,
)

_HOURLY_SCHEMA = pa.schema(
    [
        ("store_id", pa.int64()),
        ("product_id", pa.int64()),
        ("local_date", pa.date32()),
        ("hour", pa.int8()),
        ("observed_sales", pa.float64()),
        ("is_stockout", pa.int8()),
    ],
    metadata={
        b"freshmind.schema_version": SCHEMA_VERSION.encode(),
        b"freshmind.policy_version": POLICY_VERSION.encode(),
        b"freshmind.hourly_window": b"[06:00, 22:00)",
    },
)
HOURLY_SCHEMA = pa.schema(
    [
        pa.field(
            field.name,
            field.type,
            nullable=False,
            metadata=field.metadata,
        )
        for field in _HOURLY_SCHEMA
    ],
    metadata=_HOURLY_SCHEMA.metadata,
)

_RAW_FIELDS = [
    pa.field(
        field.name,
        pa.list_(pa.field("element", field.type.value_type))
        if pa.types.is_list(field.type)
        else field.type,
        nullable=field.nullable,
        metadata=field.metadata,
    )
    for field in RAW_SCHEMA
]
QUARANTINE_SCHEMA = pa.schema(_RAW_FIELDS, metadata=RAW_SCHEMA.metadata).append(
    pa.field(
        "reason_codes",
        pa.list_(pa.field("element", pa.string())),
        nullable=False,
    )
)


def describe_schema(schema: pa.Schema) -> dict[str, dict[str, bool | str]]:
    """Return a JSON-safe field type and nullability description."""
    return {
        field.name: {"type": str(field.type), "nullable": field.nullable}
        for field in schema
    }

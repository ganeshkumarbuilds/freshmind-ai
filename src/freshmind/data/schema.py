"""Published v1.0 columns. Unexpected release changes require explicit review."""

import pyarrow as pa

IDS = (
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
)
WEATHER = ("precpt", "avg_temperature", "avg_humidity", "avg_wind_level")
KEYS = ["store_id", "product_id", "dt"]
SCHEMA = pa.schema(
    [
        *((name, pa.int64()) for name in IDS),
        ("dt", pa.string()),
        ("sale_amount", pa.float64()),
        ("hours_sale", pa.list_(pa.float64())),
        ("stock_hour6_22_cnt", pa.int32()),
        ("hours_stock_status", pa.list_(pa.int64())),
        ("discount", pa.float64()),
        ("holiday_flag", pa.int32()),
        ("activity_flag", pa.int32()),
        *((name, pa.float64()) for name in WEATHER),
    ]
)


def check_schema(schema: pa.Schema) -> None:
    """Reject unrecognized names, duplicates and incompatible Arrow types."""
    if set(schema.names) != set(SCHEMA.names) or len(schema) != len(SCHEMA):
        raise ValueError(
            f"Schema columns: missing={set(SCHEMA.names) - set(schema.names)}, "
            f"unexpected={set(schema.names) - set(SCHEMA.names)} or duplicate names"
        )
    for field in SCHEMA:
        actual = schema.field(field.name).type
        if actual != field.type:
            raise ValueError(
                f"Unexpected type for {field.name}: {actual}, expected {field.type}"
            )

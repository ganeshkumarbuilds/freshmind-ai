"""Transactional PostgreSQL publication of the verified serving population."""

import uuid

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sqlalchemy import func, select, text, update
from sqlalchemy.dialects.postgresql import insert

from .artifacts import (
    FORECAST_DATE,
    HISTORY_END,
    REVISION,
    clean_records,
    heavy_preflight,
)
from .models import (
    AuditEvent,
    Category,
    ExplanationSummary,
    Forecast,
    ModelVersion,
    Product,
    Publication,
    RecommendationSummary,
    Series,
    Store,
)


def insert_rows(session, model, rows):
    for start in range(0, len(rows), 1000):
        session.execute(
            insert(model).on_conflict_do_nothing(), rows[start : start + 1000]
        )


def publish(session, artifacts):
    heavy_preflight()
    identifier = artifacts.publication_id
    session.execute(text("SELECT pg_advisory_xact_lock(1300606)"))
    previous = session.get(Publication, identifier)
    if previous is not None:
        count = session.scalar(
            select(func.count())
            .select_from(Forecast)
            .where(Forecast.publication_id == identifier)
        )
        if count != 100000:
            raise ValueError("Incomplete existing publication")
        if not previous.active:
            session.execute(
                update(Publication)
                .where(Publication.active.is_(True))
                .values(active=False)
            )
            previous.active = True
        return dict(publication=identifier, forecasts=count, reused=True)
    catalog = artifacts.catalog()
    stores = (
        catalog[["store_id", "city_id"]]
        .drop_duplicates()
        .rename(columns={"store_id": "id"})
        .to_dict("records")
    )
    products = []
    categories = {}
    for row in (
        catalog[
            [
                "product_id",
                "management_group_id",
                "first_category_id",
                "second_category_id",
                "third_category_id",
            ]
        ]
        .drop_duplicates()
        .itertuples(index=False)
    ):
        parent = None
        for level, code in enumerate(
            (
                row.management_group_id,
                row.first_category_id,
                row.second_category_id,
                row.third_category_id,
            )
        ):
            key = f"{parent}/{code}" if parent is not None else str(code)
            categories[key] = dict(
                id=key, parent_id=parent, level=level, source_code=code
            )
            parent = key
        products.append(
            dict(
                id=row.product_id,
                category_id=parent,
                first_category_id=row.first_category_id,
            )
        )
    insert_rows(session, Store, stores)
    for level in range(4):
        insert_rows(
            session, Category, [r for r in categories.values() if r["level"] == level]
        )
    insert_rows(session, Product, products)
    insert_rows(session, Series, catalog[["store_id", "product_id"]].to_dict("records"))
    # Verify existing catalog entries rather than accepting incompatible conflicts.
    for model, expected, attrs in [
        (Store, stores, ("id", "city_id")),
        (Product, products, ("id", "category_id", "first_category_id")),
    ]:
        current = {
            tuple(getattr(row, a) for a in attrs)
            for row in session.scalars(select(model))
        }
        if not {tuple(row[a] for a in attrs) for row in expected}.issubset(current):
            raise ValueError("Catalog conflict")
    source = artifacts.explanations / "summaries.parquet"
    versions = {}
    seen = set()
    expected = set(map(tuple, catalog[["store_id", "product_id"]].to_numpy()))
    provenance = dict(
        explanations=artifacts.explanation_manifest["identity"],
        catalog_source=artifacts.reconstruction_manifest["lineage"][
            "source_daily_sha256"
        ],
        published_scope="historical experimental data",
    )
    publication = Publication(
        id=identifier,
        dataset_revision=REVISION,
        forecast_date=FORECAST_DATE,
        calibration_version=artifacts.explanation_manifest["identity"][
            "calibration_sha256"
        ],
        provenance=provenance,
        active=False,
    )
    session.add(publication)
    session.flush()
    with (
        pq.ParquetFile(source) as file,
        pq.ParquetFile(artifacts.inventory / "recommendations.parquet") as original,
    ):
        parity_columns = [
            "store_id",
            "product_id",
            "target_date",
            "model",
            "prediction",
            "recommended_order",
            "expected_cost",
            "model_version",
            "calibration_version",
        ]
        for batch, reference_batch in zip(
            file.iter_batches(batch_size=4096),
            original.iter_batches(batch_size=4096, columns=parity_columns),
            strict=True,
        ):
            frame = batch.to_pandas()
            pd.testing.assert_frame_equal(
                frame[parity_columns], reference_batch.to_pandas()
            )
            records = []
            recommendations = []
            explanations = []
            for row in clean_records(frame):
                model = row["model"]
                key = (row["store_id"], row["product_id"])
                version = row["model_version"]
                if (
                    model not in ("A", "DL-B")
                    or key not in expected
                    or (model, *key) in seen
                    or not str(row["target_date"]).startswith(str(FORECAST_DATE))
                    or not str(row["history_cutoff"]).startswith(str(HISTORY_END))
                    or not str(row["training_cutoff"]).startswith("2024-05-29")
                    or row["calibration_version"] != publication.calibration_version
                ):
                    raise ValueError("Invalid or duplicate forecast membership")
                if model in versions and versions[model] != version:
                    raise ValueError("Mixed model versions")
                if model not in versions:
                    versions[model] = version
                    insert_rows(
                        session,
                        ModelVersion,
                        [
                            dict(
                                id=version,
                                code=model,
                                training_cutoff=pd.Timestamp("2024-05-29").date(),
                                feature_schema="1.0",
                            )
                        ],
                    )
                seen.add((model, *key))
                fid = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{identifier}:{model}:{key[0]}:{key[1]}:{FORECAST_DATE}",
                    )
                )
                uncertainty = {
                    k: row[k]
                    for k in (
                        "cohort",
                        "support",
                        "fallback",
                        "calibration_version",
                        "uncertainty_width",
                        "lower_80",
                        "upper_80",
                        "lower_90",
                        "upper_90",
                        "lower_95",
                        "upper_95",
                        "quantile_10",
                        "quantile_25",
                        "quantile_50",
                        "quantile_75",
                        "quantile_90",
                        "quantile_95",
                    )
                }
                if (
                    not np.isfinite(
                        [
                            row["prediction"],
                            row["recommended_order"],
                            row["shortage_probability"],
                            *([uncertainty[k] for k in ("lower_90", "upper_90")]),
                        ]
                    ).all()
                    or not uncertainty["lower_90"]
                    <= row["prediction"]
                    <= uncertainty["upper_90"]
                ):
                    raise ValueError("Invalid forecast values")
                records.append(
                    dict(
                        id=fid,
                        publication_id=identifier,
                        model_version=version,
                        model=model,
                        store_id=key[0],
                        product_id=key[1],
                        forecast_date=FORECAST_DATE,
                        history_cutoff=HISTORY_END,
                        prediction=row["prediction"],
                        uncertainty=uncertainty,
                    )
                )
                recommendation = {
                    k: row[k]
                    for k in (
                        "usable_stock",
                        "incoming_stock",
                        "inventory_position",
                        "shortage_penalty",
                        "surplus_penalty",
                        "critical_fractile",
                        "target_inventory",
                        "recommended_order",
                        "available_inventory",
                        "safety_stock",
                        "constraint_status",
                        "expected_shortage",
                        "expected_surplus",
                        "shortage_probability",
                        "expected_cost",
                    )
                }
                recommendations.append(
                    dict(
                        forecast_id=fid,
                        order_quantity=row["recommended_order"],
                        shortage_probability=row["shortage_probability"],
                        payload=recommendation,
                    )
                )
                explanation = {
                    k: row[k]
                    for k in (
                        "unconstrained_order",
                        "nonnegative_adjustment",
                        "constraint_adjustment",
                        "order_residual",
                        "explanation",
                        "detail_method",
                        "previous_observed_sales",
                        "previous_reconstructed_demand",
                        "previous_flagged_hours",
                        "previous_lower_demand",
                        "previous_upper_demand",
                        "historical_support_available",
                    )
                }
                explanations.append(dict(forecast_id=fid, payload=explanation))
            session.execute(insert(Forecast), records)
            session.execute(insert(RecommendationSummary), recommendations)
            session.execute(insert(ExplanationSummary), explanations)
    if seen != {(m, *k) for m in ("A", "DL-B") for k in expected}:
        raise ValueError("Incomplete publication")
    session.execute(
        update(Publication).where(Publication.active.is_(True)).values(active=False)
    )
    publication.active = True
    session.add(AuditEvent(action="publication", reference=identifier))
    session.flush()
    return dict(publication=identifier, forecasts=len(seen), reused=False)

"""Trusted historical publications and bounded analytical services."""

import json
from datetime import date, timedelta
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.explainability.inventory import breakdown, counterfactual, narrative
from freshmind.features.history import KEY, SALE, STOCK
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget
from freshmind.optimization.inventory import optimize
from freshmind.optimization.uncertainty import intervals
from freshmind.reconstruction.loading import verify_artifact
from freshmind.reconstruction.pipeline import DEMAND

REVISION = "01a4be637d72261d180f14a96c3c1aec8c0c1e1e"
FORECAST_DATE = date(2024, 6, 6)
HISTORY_END = date(2024, 6, 5)
HISTORY_START = date(2024, 3, 28)


class Artifacts:
    def __init__(self, root: Path):
        self.root = root
        base = root / "data/processed"
        self.reconstruction = (
            base / "reconstruction-v1/development-2f3e5fabb1-94e951c371"
        )
        self.calibration = base / "inventory-v1/calibration"
        self.inventory = base / "inventory-v1/final"
        self.explanations = base / "explainability-v1/june06"
        self.simulation = base / "inventory-v1/simulation-development"
        self.neural = base / "deep-learning-v1/evaluation"
        self.catalog_source = (
            base
            / f"freshretailnet-50k/{REVISION}/schema-1.0/development-2024-05-08-1933b5f01ed1a1e3"
        )
        self.reconstruction_manifest = verify_artifact(self.reconstruction)
        self.inventory_manifest = verify_artifact(self.inventory)
        self.explanation_manifest = verify_artifact(self.explanations)
        for directory in (self.calibration, self.simulation, self.neural):
            verify_artifact(directory)
        identity = self.explanation_manifest["identity"]
        if (
            identity["inventory_sha256"] != sha256(self.inventory / "manifest.json")
            or identity["calibration_sha256"]
            != sha256(self.calibration / "manifest.json")
            or self.inventory_manifest["forecast_date"] != str(FORECAST_DATE)
            or self.explanation_manifest["summary_rows"] != 100000
        ):
            raise ValueError("Artifact publication lineage mismatch")
        lineage = self.reconstruction_manifest["lineage"]
        if (
            sha256(self.catalog_source / "daily.parquet")
            != lineage["source_daily_sha256"]
            or sha256(self.catalog_source / "preprocessing-manifest.json")
            != lineage["source_preprocessing_manifest_sha256"]
        ):
            raise ValueError("Catalog provenance mismatch")
        self.publication_id = sha256(self.explanations / "manifest.json")
        self.tables = json.loads((self.inventory / "calibrators.json").read_text())
        self.model_metrics = pd.read_csv(self.neural / "metrics.csv")
        self.simulation_metrics = pd.read_csv(self.simulation / "metrics.csv")
        self.global_importance = pd.read_csv(self.explanations / "ridge-global.csv")
        self.neural_importance = pd.read_csv(self.explanations / "neural-global.csv")

    @cached_property
    def _catalog(self):
        columns = [
            "city_id",
            "store_id",
            "product_id",
            "management_group_id",
            "first_category_id",
            "second_category_id",
            "third_category_id",
        ]
        result = pd.read_parquet(
            self.catalog_source / "daily.parquet",
            columns=columns,
            filters=[("local_date", "==", HISTORY_START)],
        )
        if (
            len(result) != 50000
            or result.duplicated(KEY).any()
            or result.isna().any().any()
        ):
            raise ValueError("Catalog membership mismatch")
        if (
            result[["store_id", "city_id"]]
            .drop_duplicates()
            .duplicated("store_id")
            .any()
            or result[["product_id", *columns[3:]]]
            .drop_duplicates()
            .duplicated("product_id")
            .any()
        ):
            raise ValueError("Inconsistent source catalog mapping")
        return result

    def catalog(self):
        return self._catalog

    def statistics(self):
        catalog = self.catalog()
        m = self.explanation_manifest
        r = self.reconstruction_manifest["rows"]
        model = self.model_metrics.query(
            "fold=='pooled' and cohort in ['all','unflagged_proxy'] and experiment in ['MA7','A','DL-B']"
        )
        selected = self.simulation_metrics.query(
            "cohort=='all' and world=='unflagged_proxy' and ratio==3 and stock==0.5 and incoming==0 and policy in ['MA7-point','A-optimized','DL-B-optimized']"
        )
        return dict(
            dataset_revision=REVISION,
            series_count=len(catalog),
            stores=int(catalog.store_id.nunique()),
            products=int(catalog.product_id.nunique()),
            cities=int(catalog.city_id.nunique()),
            forecast_date=str(FORECAST_DATE),
            training_cutoff="2024-05-29",
            history_cutoff=str(HISTORY_END),
            units="normalized demand units",
            models=[
                {
                    "code": "A",
                    "name": "Ridge regression",
                    "status": "observed-sales champion",
                },
                {
                    "code": "DL-B",
                    "name": "LSTM",
                    "status": "provisional demand-aware candidate",
                },
            ],
            development_metrics=clean_records(
                model[
                    [
                        "experiment",
                        "cohort",
                        "targets",
                        "wape",
                        "mae",
                        "rmse",
                        "bias",
                        "coverage_pct",
                    ]
                ]
            ),
            reconstruction=dict(
                hourly_rows=int(r["hourly_rows"]),
                observed_sales=r["observed"],
                estimated_demand=r["estimated"],
                estimated_lost_demand=r["lost"],
            ),
            simulated_inventory=clean_records(
                selected[["policy", "targets", "total_cost", "fill_rate"]]
            ),
            explanations=dict(
                summary_rows=m["summary_rows"],
                ridge_details=m["ridge_details"],
                ridge_feature_rows=m["ridge_feature_rows"],
                neural_details=m["neural_details"],
            ),
            provenance=dict(
                publication=self.publication_id,
                scope="historical development and simulated scenarios",
            ),
        )

    def history(self, start, end, store_id=None, product_id=None, category=None):
        if not HISTORY_START <= start <= end <= HISTORY_END:
            raise ValueError("Historical date range unavailable")
        catalog = self.catalog() if category is not None else None
        allowed = (
            None
            if catalog is None
            else catalog.loc[
                catalog.first_category_id == category, "product_id"
            ].unique()
        )
        columns = [*KEY, SALE, DEMAND, STOCK]
        rows = []
        with pq.ParquetFile(self.reconstruction / "daily.parquet") as file:
            day = start
            while day <= end:
                if day <= date(2024, 5, 29):
                    current = file.read_row_group(
                        (day - HISTORY_START).days, columns=columns
                    ).to_pandas()
                else:
                    current = pd.read_parquet(
                        self.calibration / f"labels-{day}.parquet", columns=columns
                    )
                if store_id is not None:
                    current = current.loc[current.store_id == store_id]
                if product_id is not None:
                    current = current.loc[current.product_id == product_id]
                if allowed is not None:
                    current = current.loc[current.product_id.isin(allowed)]
                count = len(current)
                if count:
                    rows.append(
                        dict(
                            date=str(day),
                            observations=count,
                            observed_sales=float(current[SALE].sum()),
                            reconstructed_demand=float(current[DEMAND].sum()),
                            estimated_lost_demand=float(
                                (current[DEMAND] - current[SALE]).sum()
                            ),
                            flagged_hours=int(current[STOCK].sum()),
                            selling_hours=count * 16,
                            stockout_exposure=float(
                                current[STOCK].sum() / (count * 16)
                            ),
                        )
                    )
                day += timedelta(days=1)
        return rows

    def plan(self, forecast, scenario, coverage):
        table = self.tables[
            f"{forecast.model}-{'observed' if forecast.model == 'A' else 'proxy'}"
        ][str(forecast.uncertainty["cohort"])]
        demand = np.maximum(forecast.prediction + np.asarray(table["scenarios"]), 0)
        lower, upper = intervals(forecast.prediction, table, coverage)
        result = optimize(demand, scenario, central=forecast.prediction)
        detail = breakdown(scenario, result)
        return dict(
            forecast_id=forecast.id,
            model=forecast.model,
            model_version=forecast.model_version,
            calibration_version=forecast.uncertainty["calibration_version"],
            forecast_date=str(forecast.forecast_date),
            point_forecast=forecast.prediction,
            lower=float(lower),
            upper=float(upper),
            coverage=coverage,
            support=table["support"],
            fallback=table["fallback"],
            inventory=detail,
            safety_stock=result.safety_stock,
            explanation=narrative(forecast.model, forecast.prediction, None, detail),
            limitations="Normalized demand units; estimated scenario quantities and costs.",
        )

    def sensitivity(self, forecast, scenario, changes):
        table = self.tables[
            f"{forecast.model}-{'observed' if forecast.model == 'A' else 'proxy'}"
        ][str(forecast.uncertainty["cohort"])]
        demand = np.maximum(forecast.prediction + np.asarray(table["scenarios"]), 0)
        return counterfactual(demand, forecast.prediction, scenario, changes)


def clean_records(frame):
    return json.loads(
        frame.to_json(orient="records", date_format="iso", double_precision=15)
    )


def heavy_preflight():
    check_memory_budget(capture_snapshot(), min_available_bytes=2500000000)

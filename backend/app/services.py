"""Database read models and bounded explanation service."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import BoundedSemaphore, Lock

from fastapi import HTTPException
from sqlalchemy import select

from .artifacts import FORECAST_DATE, heavy_preflight
from .models import Forecast, Product, Publication, RecommendationSummary, SavedScenario
from .schemas import ForecastView


def active_forecasts():
    return (
        select(Forecast, RecommendationSummary)
        .join(Publication, Forecast.publication_id == Publication.id)
        .join(RecommendationSummary, RecommendationSummary.forecast_id == Forecast.id)
        .where(Publication.active.is_(True))
    )


def forecast_query(
    store_id=None, product_id=None, model=None, category=None, forecast_date=None
):
    if forecast_date is not None and forecast_date != FORECAST_DATE:
        raise HTTPException(404, "Forecast date unavailable")
    query = active_forecasts()
    if store_id is not None:
        query = query.where(Forecast.store_id == store_id)
    if product_id is not None:
        query = query.where(Forecast.product_id == product_id)
    if model is not None:
        query = query.where(Forecast.model == model)
    if category is not None:
        query = query.join(Product, Product.id == Forecast.product_id).where(
            Product.first_category_id == category
        )
    return query


def get_forecast(session, fid):
    row = session.execute(active_forecasts().where(Forecast.id == fid)).one_or_none()
    if row is None:
        raise HTTPException(404, "Forecast unavailable")
    return row


def forecast_view(row):
    f, r = row
    return ForecastView(
        id=f.id,
        store_id=f.store_id,
        product_id=f.product_id,
        model=f.model,
        model_version=f.model_version,
        publication_id=f.publication_id,
        forecast_date=f.forecast_date,
        history_cutoff=f.history_cutoff,
        prediction=f.prediction,
        uncertainty=f.uncertainty,
        recommendation=r.payload,
    )


def owned_scenario(session, user_id, scenario_id):
    result = session.scalar(
        select(SavedScenario).where(
            SavedScenario.user_id == user_id, SavedScenario.id == scenario_id
        )
    )
    if result is None:
        raise HTTPException(404, "Scenario unavailable")
    return result


class Explanations:
    def __init__(self, artifacts):
        self.artifacts = artifacts
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.slot = BoundedSemaphore(1)
        self.cache = OrderedDict()
        self.lock = Lock()

    def compute(self, forecast, detail):
        import pandas as pd

        from freshmind.explainability.inventory import narrative
        from freshmind.explainability.schemas import ExplanationRequest, retrieve
        from freshmind.optimization.inventory import Scenario

        root = self.artifacts.root
        request = ExplanationRequest(
            forecast.store_id,
            forecast.product_id,
            forecast.forecast_date,
            forecast.model,
            scenario=Scenario(stock=0.5),
            detail=detail,
            forecast_version=forecast.model_version,
            calibration_version=forecast.uncertainty["calibration_version"],
        )
        if detail == "detailed" and forecast.model == "DL-B":
            filters = [
                ("store_id", "==", forecast.store_id),
                ("product_id", "==", forecast.product_id),
            ]
            cached = pd.read_parquet(
                self.artifacts.explanations / "neural-fidelity.parquet", filters=filters
            )
            if len(cached) == 1:
                from dataclasses import replace

                result = retrieve(root, replace(request, detail="summary")).to_dict()
                row = cached.iloc[0]
                contributions = pd.read_parquet(
                    self.artifacts.explanations / "neural-contributions.parquet",
                    filters=filters,
                )
                best = contributions.iloc[
                    contributions.demand_contribution.abs().argmax()
                ]
                result["request"]["detail"] = "detailed"
                result["local"] = dict(
                    method="integrated gradients",
                    baseline="zero-demand with original availability masks and calendar held fixed",
                    reference=float(row.reference_prediction),
                    prediction=float(row.prediction),
                    residual=float(row.residual),
                    passed=bool(row.passed),
                    steps=int(row.steps),
                    contributions=[
                        dict(
                            lag_days=int(r.lag_days),
                            contribution=float(r.demand_contribution),
                            mask_contribution=float(r.mask_contribution),
                            availability=float(r.availability),
                        )
                        for r in contributions.itertuples()
                    ],
                    ablations={
                        str(k): float(row[f"ablation_{k}"]) for k in (1, 7, 14, 28)
                    },
                )
                result["text"] = narrative(
                    forecast.model,
                    forecast.prediction,
                    dict(
                        label=f"Demand {best.lag_days} days before the target",
                        contribution=float(best.demand_contribution),
                    ),
                    result["inventory"],
                )
                result["computation"]["cache"] = "precomputed"
                return result
            heavy_preflight()
        return retrieve(root, request).to_dict()

    def get(self, forecast, detail):
        key = (
            forecast.id,
            forecast.model_version,
            forecast.uncertainty["calibration_version"],
            self.artifacts.publication_id,
            detail,
        )
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        if not self.slot.acquire(blocking=False):
            raise HTTPException(429, "Explanation worker busy")
        try:
            future = self.executor.submit(self.compute, forecast, detail)
        except Exception:
            self.slot.release()
            raise
        future.add_done_callback(lambda _: self.slot.release())
        try:
            result = future.result(timeout=20)
        except TimeoutError:
            raise HTTPException(503, "Explanation computation timed out") from None
        except (ValueError, RuntimeError, OSError):
            raise HTTPException(503, "Explanation unavailable") from None
        with self.lock:
            self.cache[key] = result
            while len(self.cache) > 64:
                self.cache.popitem(last=False)
        return result

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)

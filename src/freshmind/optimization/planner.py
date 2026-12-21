"""Typed scenario interface over a verified calibrated forecast artifact."""

import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from freshmind.reconstruction.loading import verify_artifact

from .inventory import Recommendation, Scenario, optimize
from .uncertainty import intervals


@dataclass(frozen=True)
class PlannerRequest:
    store_id: int
    product_id: int
    forecast_date: date
    model: str
    scenario: Scenario
    coverage: float = 0.9


@dataclass(frozen=True)
class PlannerResponse:
    request: PlannerRequest
    point_forecast: float
    lower: float
    upper: float
    inventory_position: float
    recommendation: Recommendation
    support: int
    fallback: str
    model_version: str
    calibration_version: str
    explanation: str

    def to_dict(self):
        result = asdict(self)
        result["request"]["forecast_date"] = self.request.forecast_date.isoformat()
        return result


def recommend(artifact: Path, request: PlannerRequest) -> PlannerResponse:
    manifest = verify_artifact(artifact)
    if (
        request.model not in ("A", "DL-B")
        or request.coverage not in (0.8, 0.9, 0.95)
        or str(request.forecast_date) != manifest["forecast_date"]
    ):
        raise ValueError("Unsupported forecast request")
    rows = pd.read_parquet(
        artifact / "recommendations.parquet",
        filters=[
            ("store_id", "==", request.store_id),
            ("product_id", "==", request.product_id),
            ("model", "==", request.model),
            ("target_date", "==", pd.Timestamp(request.forecast_date)),
        ],
    )
    if len(rows) != 1:
        raise ValueError("Forecast key unavailable or duplicated")
    row = rows.iloc[0]
    point = float(row.prediction)
    tables = json.loads((artifact / "calibrators.json").read_text())
    table = tables[
        f"{request.model}-{'observed' if request.model == 'A' else 'proxy'}"
    ][str(int(row.cohort))]
    demand = np.maximum(point + np.asarray(table["scenarios"]), 0)
    lower, upper = intervals(point, table, request.coverage)
    result = optimize(demand, request.scenario, central=point)
    return PlannerResponse(
        request,
        point,
        float(lower),
        float(upper),
        request.scenario.position,
        result,
        table["support"],
        table["fallback"],
        str(row.model_version),
        str(row.calibration_version),
        "Expected marginal shortage and surplus cost minimized over feasible orders."
        if result.status == "feasible"
        else result.status,
    )

"""Offline typed explanation request for any published June 6 series."""

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from freshmind.deep_learning.models import DemandLSTM
from freshmind.optimization.calibration import LSTM, SOURCE
from freshmind.optimization.inventory import Scenario
from freshmind.optimization.planner import PlannerRequest, recommend
from freshmind.reconstruction.loading import verify_artifact

from .inventory import breakdown, counterfactual, narrative
from .neural import ablate, adaptive
from .pipeline import FORECAST, INVENTORY
from .reconstruction import historical_evidence, hour_evidence
from .uncertainty import explain_uncertainty


@dataclass(frozen=True)
class ExplanationRequest:
    store_id: int
    product_id: int
    forecast_date: date
    model: str
    scenario: Scenario = field(default_factory=lambda: Scenario(stock=0.5))
    coverage: float = 0.9
    detail: str = "summary"
    forecast_version: str | None = None
    calibration_version: str | None = None


@dataclass(frozen=True)
class ExplanationResponse:
    request: ExplanationRequest
    forecast: dict
    local: dict | None
    global_reference: str
    reconstruction: dict
    uncertainty: dict
    inventory: dict
    scenarios: list
    text: str
    limitations: list
    computation: dict
    artifact_version: str

    def to_dict(self):
        output = asdict(self)
        output["request"]["forecast_date"] = self.request.forecast_date.isoformat()
        return output


def retrieve(root: Path, request: ExplanationRequest):
    started = time.perf_counter()
    artifact = root / "data/processed/explainability-v1/june06"
    manifest = verify_artifact(artifact)
    inventory = root / INVENTORY / "final"
    verify_artifact(inventory)
    if (
        request.model not in ("A", "DL-B")
        or request.forecast_date != FORECAST.date()
        or request.coverage not in (0.8, 0.9, 0.95)
        or request.detail not in ("summary", "detailed")
    ):
        raise ValueError("Unsupported explanation request")
    filters = [
        ("store_id", "==", request.store_id),
        ("product_id", "==", request.product_id),
    ]
    rows = pd.read_parquet(
        artifact / "summaries.parquet",
        filters=[*filters, ("model", "==", request.model)],
    )
    if len(rows) != 1:
        raise ValueError("Unknown or duplicate series")
    row = rows.iloc[0]
    if (
        request.forecast_version is not None
        and request.forecast_version != row.model_version
        or request.calibration_version is not None
        and request.calibration_version != row.calibration_version
    ):
        raise ValueError("Incompatible explanation version")
    tables = json.loads((inventory / "calibrators.json").read_text())
    table = tables[
        f"{request.model}-{'observed' if request.model == 'A' else 'proxy'}"
    ][str(int(row.cohort))]
    demand = np.maximum(row.prediction + np.asarray(table["scenarios"]), 0)
    diagnostic = pd.read_csv(
        root / INVENTORY / "simulation-development/diagnostics.csv"
    )
    view = "observed" if request.model == "A" else "proxy"
    d = diagnostic.loc[
        (diagnostic.model == request.model)
        & (diagnostic.view == view)
        & (diagnostic.level == request.coverage)
    ]
    coverage = float(d.hits.sum() / d["count"].sum())
    uncertainty = explain_uncertainty(
        row,
        table,
        request.coverage,
        dict(
            coverage=coverage,
            period="2024-05-16 through 2024-05-29",
            targets=int(d["count"].sum()),
        ),
    )
    planner = recommend(
        inventory,
        PlannerRequest(
            request.store_id,
            request.product_id,
            request.forecast_date,
            request.model,
            request.scenario,
            request.coverage,
        ),
    )
    decision = breakdown(request.scenario, planner.recommendation)
    scenarios = counterfactual(
        demand,
        float(row.prediction),
        request.scenario,
        [
            {"incoming": request.scenario.incoming + 0.5},
            {"shortage_cost": 5.0},
            {"capacity": 0.75},
            {"increment": 0.5},
        ],
    )
    historical = pd.read_parquet(
        root / INVENTORY / "calibration/labels-2024-06-05.parquet", filters=filters
    )
    evidence = historical_evidence(historical.iloc[0])
    evidence["date"] = "2024-06-05"
    local = None
    top = None
    if request.detail == "detailed":
        if request.model == "A":
            detail = pd.read_parquet(
                artifact / "ridge-contributions.parquet", filters=filters
            )
            local = dict(
                method="exact standardized linear",
                features=json.loads(detail.to_json(orient="records")),
                reference=float(detail.reference_prediction.iloc[0]),
                clipping=float(detail.clipping.iloc[0]),
                residual=float(detail.residual.iloc[0]),
            )
            best = detail.iloc[detail.absolute_contribution.argmax()]
            top = dict(label=best.label, contribution=float(best.contribution))
        else:
            members = pd.read_parquet(artifact / "members.parquet")
            position = np.flatnonzero(
                (members.store_id == request.store_id)
                & (members.product_id == request.product_id)
            )
            seq = np.load(artifact / "sequence.npy", mmap_mode="r", allow_pickle=False)
            cal = np.load(artifact / "calendar.npy", mmap_mode="r", allow_pickle=False)
            try:
                x = torch.from_numpy(np.array(seq[position]))
                calendar = torch.from_numpy(np.array(cal[position]))
            finally:
                seq._mmap.close()
                cal._mmap.close()
            unit = root / LSTM
            verify_artifact(unit)
            weights = torch.load(
                unit / "weights.pt", weights_only=True, map_location="cpu"
            )
            model = DemandLSTM(weights["hidden"])
            model.load_state_dict(weights["weights"])
            torch.set_num_threads(1)
            r = adaptive(
                model, x, calendar, weights["scale"], manifest["configuration"]
            )
            np.testing.assert_allclose(
                r["prediction"][0],
                row.prediction,
                atol=manifest["configuration"]["prediction_atol"],
                rtol=manifest["configuration"]["prediction_rtol"],
            )
            windows = ablate(model, x, calendar, weights["scale"])
            effect = r["contributions"][0, :, 0]
            local = dict(
                method="integrated gradients",
                baseline="zero-demand with original availability masks and calendar held fixed",
                contributions=[
                    dict(
                        lag_days=28 - i,
                        contribution=float(v),
                        mask_contribution=0.0,
                        availability=float(x[0, i, 1]),
                    )
                    for i, v in enumerate(effect)
                ],
                reference=float(r["reference"][0]),
                prediction=float(r["prediction"][0]),
                residual=float(r["residual"][0]),
                passed=bool(r["passed"][0]),
                steps=r["steps"],
                ablations={str(k): float(v[0]) for k, v in windows.items()},
            )
            i = int(np.abs(effect).argmax())
            top = dict(
                label=f"Demand {28 - i} days before the target",
                contribution=float(effect[i]),
            )
        previous = pd.read_parquet(
            root / SOURCE / "hourly.parquet",
            filters=[*filters, ("local_date", "==", pd.Timestamp("2024-05-29"))],
        )
        evidence["may29_hourly"] = [
            hour_evidence(r) for r in previous.itertuples(index=False)
        ]
    return ExplanationResponse(
        request,
        dict(
            point=float(row.prediction),
            target="fulfilled sales"
            if request.model == "A"
            else "estimated latent demand",
            training_cutoff="2024-05-29",
            history_cutoff="2024-06-05",
            model_version=row.model_version,
            calibration_version=row.calibration_version,
        ),
        local,
        "ridge-global.csv" if request.model == "A" else "neural-global.csv",
        evidence,
        uncertainty,
        decision,
        scenarios,
        narrative(request.model, float(row.prediction), top, decision),
        [
            "Attributions describe model behavior and depend on the reference.",
            "Reconstructed demand is estimated and intervals use pooled proxy evidence.",
            "Inventory quantities, marginal costs and risks are scenario estimates.",
        ],
        dict(seconds=time.perf_counter() - started, scope=request.detail),
        manifest["identity"]["implementation_sha256"],
    )

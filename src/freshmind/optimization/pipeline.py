"""Publish final calibrated forecasts and feasible reference recommendations."""

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from freshmind.data.acquisition import sha256
from freshmind.features.history import KEY, SALE, STOCK
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget
from freshmind.reconstruction.loading import verify_artifact

from .calibration import INFERENCE, configuration
from .inventory import performance
from .simulation import diagnostic
from .uncertainty import calibrate, empirical_quantile


def publish(root):
    cfg = configuration(root)
    parent = root / "data/processed/inventory-v1"
    source = parent / "calibration"
    receipt = verify_artifact(source)
    identity = dict(
        calibration_sha256=sha256(source / "manifest.json"),
        config_sha256=sha256(root / "configs/inventory_optimization.toml"),
        implementation_sha256=sha256(Path(__file__)),
    )
    final = parent / "final"
    if final.exists():
        if verify_artifact(final)["identity"] != identity:
            raise ValueError("Incompatible final calibration")
        return final
    check_memory_budget(
        capture_snapshot(), min_available_bytes=cfg["minimum_available_ram"]
    )
    started = time.perf_counter()
    pred = pd.read_parquet(source / "predictions.parquet")
    labels = pd.read_parquet(
        source / "labels.parquet", columns=[*KEY, "target_date", SALE, STOCK]
    )
    inference = pd.read_parquet(source / f"predictions-{INFERENCE.date()}.parquet")
    keys = [*KEY, "target_date"]
    if (
        len(pred) != receipt["prediction_rows"]
        or pred.duplicated(keys + ["model"]).any()
        or labels.duplicated(keys).any()
        or not pred.target_date.between(
            pd.Timestamp(cfg["calibration_start"]), pd.Timestamp(cfg["calibration_end"])
        ).all()
    ):
        raise ValueError("Invalid calibration labels or forecasts")
    joined = pred.merge(labels, on=keys, validate="many_to_one")
    if len(joined) != len(pred):
        raise ValueError("Unmatched calibration keys")
    calibrators = {}
    diagnostics = []
    summary = []
    frames = []
    for model in ("A", "DL-B"):
        subset = joined.loc[joined.model == model]
        for view in ("observed", "proxy"):
            eligible = subset if view == "observed" else subset.loc[subset[STOCK] == 0]
            point = eligible.prediction.to_numpy()
            actual = eligible[SALE].to_numpy()
            cohort = eligible.cohort.to_numpy()
            residual = actual - point
            table = calibrate(
                residual,
                cohort,
                cfg["minimum_support"],
                cfg["coverage_levels"],
                cfg["scenario_count"],
            )
            calibrators[f"{model}-{view}"] = table
            diagnostics.extend(
                dict(row, model=model, view=view, assessment="calibration-in-sample")
                for row in diagnostic(
                    point, actual, cohort, table, cfg["coverage_levels"]
                )
            )
            for level in cfg["coverage_levels"]:
                radii = np.array(
                    [table[str(c)]["radii"][str(level)] for c in range(9)]
                )[cohort]
                lo = np.maximum(point - radii, 0)
                hi = point + radii
                width = hi - lo
                q = 0.5 * (1 - level)
                loss_lo = np.maximum(q * (actual - lo), (q - 1) * (actual - lo))
                loss_hi = np.maximum((1 - q) * (actual - hi), -q * (actual - hi))
                summary.append(
                    dict(
                        model=model,
                        view=view,
                        level=level,
                        targets=len(actual),
                        coverage=float(((actual >= lo) & (actual <= hi)).mean()),
                        mean_width=float(width.mean()),
                        median_width=float(np.median(width)),
                        pinball=float((loss_lo + loss_hi).mean() / 2),
                    )
                )
        primary = calibrators[f"{model}-{'observed' if model == 'A' else 'proxy'}"]
        frame = inference.loc[inference.model == model].copy()
        point = frame.prediction.to_numpy()
        cohort = frame.cohort.to_numpy()
        cu = cfg["shortage_cost"]
        co = cfg["surplus_cost"]
        position = cfg["default_stock"] + cfg["default_incoming"]
        ratio = cu / (cu + co)
        frame["calibration_cutoff"] = pd.Timestamp(cfg["calibration_end"])
        frame["calibration_version"] = identity["calibration_sha256"]
        frame["inventory_position"] = position
        frame["usable_stock"] = cfg["default_stock"]
        frame["incoming_stock"] = cfg["default_incoming"]
        frame["shortage_penalty"] = cu
        frame["surplus_penalty"] = co
        frame["critical_fractile"] = ratio
        for level in cfg["coverage_levels"]:
            radius = np.array([primary[str(c)]["radii"][str(level)] for c in range(9)])[
                cohort
            ]
            suffix = str(round(level * 100))
            frame[f"lower_{suffix}"] = np.maximum(point - radius, 0)
            frame[f"upper_{suffix}"] = point + radius
        for quantile in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95):
            frame[f"quantile_{int(quantile * 100)}"] = np.maximum(
                point
                + np.array(
                    [primary[str(c)]["quantiles"][str(quantile)] for c in range(9)]
                )[cohort],
                0,
            )
        frame["uncertainty_width"] = frame.upper_90 - frame.lower_90
        frame["support"] = np.array([primary[str(c)]["support"] for c in range(9)])[
            cohort
        ]
        frame["fallback"] = np.array([primary[str(c)]["fallback"] for c in range(9)])[
            cohort
        ]
        target = np.maximum(
            point
            + np.array(
                [
                    empirical_quantile(primary[str(c)]["scenarios"], ratio)
                    for c in range(9)
                ]
            )[cohort],
            0,
        )
        frame["target_inventory"] = target
        frame["recommended_order"] = np.maximum(target - position, 0)
        frame["available_inventory"] = position + frame.recommended_order
        frame["safety_stock"] = frame.available_inventory - point
        frame["constraint_status"] = "feasible"
        frame["explanation"] = (
            "Empirical residual demand quantile minus eligible inventory, floored at zero."
        )
        for name in (
            "expected_shortage",
            "expected_surplus",
            "shortage_probability",
            "expected_cost",
        ):
            frame[name] = 0.0
        for code in range(9):
            indices = np.flatnonzero(cohort == code)
            for start in range(0, len(indices), 4096):
                ix = indices[start : start + 4096]
                demand = np.maximum(
                    point[ix, None]
                    + np.array(primary[str(code)]["scenarios"])[None, :],
                    0,
                )
                available = frame.available_inventory.to_numpy()[ix, None]
                p = performance(available, demand, cu, co)
                for name, values in [
                    ("expected_shortage", p["unmet"].mean(1)),
                    ("expected_surplus", p["surplus"].mean(1)),
                    ("shortage_probability", (demand > available).mean(1)),
                    ("expected_cost", p["cost"].mean(1)),
                ]:
                    frame.iloc[ix, frame.columns.get_loc(name)] = values
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    if (
        len(result) != receipt["inference_rows"]
        or result.duplicated(keys + ["model"]).any()
        or not result.target_date.eq(INFERENCE).all()
        or not np.isfinite(result.select_dtypes("number")).all().all()
        or (result.recommended_order < 0).any()
    ):
        raise ValueError("Invalid recommendation panel")
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        result.to_parquet(stage / "recommendations.parquet", index=False)
        pd.DataFrame(diagnostics).to_csv(stage / "calibration-cohorts.csv", index=False)
        pd.DataFrame(summary).to_csv(stage / "calibration-summary.csv", index=False)
        (stage / "calibrators.json").write_text(json.dumps(calibrators, indent=2))
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    identity=identity,
                    rows=len(result),
                    calibration_cutoff=cfg["calibration_end"],
                    forecast_date=cfg["inference_date"],
                    model_training_cutoff=cfg["model_training_cutoff"],
                    scenario=cfg,
                    seconds=time.perf_counter() - started,
                    peak_rss=capture_snapshot().tree_rss_bytes,
                    physical={p.name: sha256(p) for p in stage.iterdir()},
                ),
                indent=2,
            )
        )
        stage.rename(final)
    return final

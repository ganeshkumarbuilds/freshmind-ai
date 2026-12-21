"""Versioned explanation publication from verified historical inference state."""

import hashlib
import json
import platform
import tempfile
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from freshmind.data.acquisition import sha256
from freshmind.deep_learning.models import DemandLSTM
from freshmind.deep_learning.sequences import batch
from freshmind.deep_learning.training import predict
from freshmind.features.history import CATEGORY, CONTEXT, KEY, SALE, STOCK, History
from freshmind.forecasting.inference import load_bundle
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget
from freshmind.optimization.calibration import BASE, LSTM, RIDGE, SOURCE
from freshmind.optimization.inventory import Scenario, optimize, performance
from freshmind.optimization.uncertainty import cohort_codes, empirical_quantile
from freshmind.reconstruction.forecasting import GROUP_A, KEY_DATE
from freshmind.reconstruction.loading import DATES, verify_artifact
from freshmind.reconstruction.pipeline import DEMAND, sample_indices

from .inventory import counterfactual
from .linear import contributions, feature_metadata
from .neural import ablate, adaptive
from .reconstruction import reconcile_hours

FORECAST = pd.Timestamp("2024-06-06")
INVENTORY = "data/processed/inventory-v1"


def configuration(root):
    cfg = tomllib.loads((root / "configs/explainability.toml").read_text())
    if (
        cfg["forecast_date"],
        cfg["training_cutoff"],
        cfg["history_cutoff"],
        cfg["max_tree_rss"],
        cfg["minimum_available_ram"],
    ) != ("2024-06-06", "2024-05-29", "2024-06-05", 2500000000, 2500000000):
        raise ValueError("Invalid explanation temporal contract")
    return cfg


def historical_inputs(root):
    source = root / SOURCE
    verify_artifact(source)
    cal = root / INVENTORY / "calibration"
    verify_artifact(cal)
    members = pd.read_parquet(
        root / BASE / "source-arrays-v1/members.parquet", columns=KEY
    )
    h = History()
    values = []
    with pq.ParquetFile(source / "daily.parquet") as file:
        for i, day in enumerate(DATES):
            frame = file.read_row_group(
                i, columns=[*KEY, SALE, STOCK, CATEGORY, *CONTEXT, DEMAND]
            ).to_pandas()
            if not frame[KEY].equals(members):
                raise ValueError("Historical membership mismatch")
            values.append(frame[DEMAND].to_numpy(dtype=np.float32))
            if i >= 42:
                h.observe(day.date(), frame.set_index(KEY))
    for day in pd.date_range("2024-05-30", "2024-06-05"):
        frame = pd.read_parquet(cal / f"labels-{day.date()}.parquet")
        if not frame[KEY].equals(members) or not frame.target_date.eq(day).all():
            raise ValueError("Calibration history mismatch")
        h.observe(day.date(), frame.set_index(KEY))
        values.append(frame[DEMAND].to_numpy(dtype=np.float32))
    predictors = h.predict(FORECAST.date()).reset_index()
    if not predictors[KEY].equals(members):
        raise ValueError("Final history membership mismatch")
    return members, predictors, np.stack(values), frame


def representative(root, members, cfg):
    base = sample_indices(root, members)
    features = root / "data/processed/ml-v1/development-causal-replay-v1"
    verify_artifact(features)
    with pq.ParquetFile(features / "predictors.parquet") as f:
        frame = f.read_row_group(
            41, columns=[*KEY, "sales_mean_28", "stockout_fraction_28"]
        ).to_pandas()
    if not frame[KEY].equals(members):
        raise ValueError("Sampling membership mismatch")
    codes = cohort_codes(
        frame.sales_mean_28.to_numpy(), frame.stockout_fraction_28.to_numpy()
    )
    rng = np.random.default_rng(cfg["seed"])
    remaining = np.setdiff1d(np.arange(len(members)), base)
    count = cfg["representative_series"] - len(base)
    # Proportional allocation with deterministic random ordering inside each cohort.
    chosen = []
    for code in range(9):
        pool = remaining[codes[remaining] == code]
        n = round(count * len(pool) / len(remaining))
        chosen.extend(rng.permutation(pool)[:n])
    chosen = np.asarray(chosen, dtype=int)
    if len(chosen) < count:
        chosen = np.r_[
            chosen,
            rng.permutation(np.setdiff1d(remaining, chosen))[: count - len(chosen)],
        ]
    return np.sort(np.r_[base, chosen[:count]]), base


def linear_records(keys, result, names):
    n = len(keys)
    width = len(names)
    meta = feature_metadata(names)
    record = keys.loc[keys.index.repeat(width)].reset_index(drop=True)
    for col in ("feature", "label", "family", "units", "interpretation"):
        record[col] = np.tile([r[col] for r in meta], n)
    for name, value in [
        ("raw_value", result["raw"]),
        ("transformed_value", result["transformed"]),
        ("missing", result["missing"]),
        ("contribution", result["contributions"]),
    ]:
        record[name] = value.ravel()
    record["absolute_contribution"] = record.contribution.abs()
    record["reference_value"] = 0.0
    record["raw_reference_value"] = np.tile(result["reference_raw"], n)
    record["coefficient"] = np.tile(result["coefficients"], n)
    record["reference_prediction"] = result["reference"]
    record["raw_prediction"] = np.repeat(result["raw_prediction"], width)
    record["prediction"] = np.repeat(result["prediction"], width)
    record["clipping"] = np.repeat(result["clipping"], width)
    record["residual"] = np.repeat(result["residual"], width)
    return record


def global_ridge(root, members, indices, cfg):
    source = root / "data/processed/ml-v1/development-causal-replay-v1"
    verify_artifact(source)
    base = (
        root
        / "data/processed/ml-full-population/development-causal-replay-v1-cf5bd6e68f94"
    )
    records = []
    max_error = 0.0
    with pq.ParquetFile(source / "predictors.parquet") as file:
        for fold, cutoff in ((1, 41), (2, 48), (3, 55)):
            unit = base / f"fold-{fold}-A-ridge"
            verify_artifact(unit)
            model = load_bundle(unit / "model.joblib", GROUP_A).estimator
            pred = pd.read_parquet(
                unit / "predictions.parquet", columns=[*KEY_DATE, "prediction"]
            )
            for i in range(cutoff, cutoff + 7):
                frame = (
                    file.read_row_group(
                        i, columns=[*KEY_DATE, *GROUP_A, "stockout_fraction_28"]
                    )
                    .to_pandas()
                    .iloc[indices]
                    .reset_index(drop=True)
                )
                if not frame[KEY].equals(members.iloc[indices].reset_index(drop=True)):
                    raise ValueError("Global Ridge membership mismatch")
                result = contributions(model, frame.loc[:, list(GROUP_A)], GROUP_A)
                saved = frame[KEY_DATE].merge(pred, on=KEY_DATE, validate="one_to_one")
                np.testing.assert_allclose(
                    result["prediction"],
                    saved.prediction,
                    rtol=cfg["prediction_rtol"],
                    atol=cfg["prediction_atol"],
                )
                max_error = max(max_error, float(np.abs(result["residual"]).max()))
                keys = frame[KEY_DATE].assign(
                    fold=fold,
                    cohort=cohort_codes(
                        frame.sales_mean_28.to_numpy(),
                        frame.stockout_fraction_28.to_numpy(),
                    ),
                )
                records.append(linear_records(keys, result, GROUP_A))
    all_rows = pd.concat(records, ignore_index=True)
    all_rows["positive"] = all_rows.contribution > 0
    all_rows["negative"] = all_rows.contribution < 0
    groups = []
    for dimensions in [
        ["feature", "family"],
        ["fold", "feature", "family"],
        ["cohort", "feature", "family"],
        ["family"],
    ]:
        group = all_rows.groupby(dimensions, as_index=False).agg(
            mean_absolute=("absolute_contribution", "mean"),
            mean_signed=("contribution", "mean"),
            positive_rate=("positive", "mean"),
            negative_rate=("negative", "mean"),
            observations=("contribution", "size"),
        )
        group["aggregation"] = "-".join(dimensions)
        groups.append(group)
    return pd.concat(groups, ignore_index=True), max_error


def neural_details(
    model, sequence, calendar, scale, indices, members, cfg, kind="zero"
):
    rows = []
    fidelity = []
    started = time.perf_counter()
    for start in range(0, len(indices), cfg["ig_batch_size"]):
        ix = indices[start : start + cfg["ig_batch_size"]]
        x = torch.from_numpy(sequence[ix])
        cal = torch.from_numpy(calendar[ix])
        r = adaptive(model, x, cal, scale, cfg, kind)
        windows = ablate(model, x, cal, scale, kind)
        keys = members.iloc[ix].reset_index(drop=True)
        record = keys.loc[keys.index.repeat(28)].reset_index(drop=True)
        record["lag_days"] = np.tile(np.arange(28, 0, -1), len(ix))
        record["demand_contribution"] = r["contributions"][:, :, 0].ravel()
        record["mask_contribution"] = r["contributions"][:, :, 1].ravel()
        record["normalized_demand"] = sequence[ix, :, 0].ravel()
        record["availability"] = sequence[ix, :, 1].ravel()
        record["reference_kind"] = kind
        rows.append(record)
        frame = keys.assign(
            prediction=r["prediction"],
            reference_prediction=r["reference"],
            residual=r["residual"],
            initial_residual=r["initial_residual"],
            passed=r["passed"],
            steps=r["steps"],
            reference_kind=kind,
        )
        for days, values in windows.items():
            frame[f"ablation_{days}"] = values
            frame[f"ig_{days}"] = r["contributions"][:, -days:, 0].sum(1)
        fidelity.append(frame)
    return (
        pd.concat(rows, ignore_index=True),
        pd.concat(fidelity, ignore_index=True),
        time.perf_counter() - started,
    )


def verify_inventory(rows, tables, cfg):
    result = rows.copy()
    position = result.inventory_position.to_numpy()
    target = result.target_inventory.to_numpy()
    order = result.recommended_order.to_numpy()
    result["unconstrained_order"] = target - position
    result["nonnegative_adjustment"] = np.maximum(position - target, 0)
    result["constraint_adjustment"] = 0.0
    result["order_residual"] = (
        result.unconstrained_order + result.nonnegative_adjustment - order
    )
    np.testing.assert_allclose(result.order_residual, 0, atol=cfg["inventory_atol"])
    np.testing.assert_allclose(
        result.available_inventory, position + order, atol=cfg["inventory_atol"]
    )
    cost_error = 0.0
    interval_error = 0.0
    for (model, code), frame in result.groupby(["model", "cohort"]):
        table = tables[f"{model}-{'observed' if model == 'A' else 'proxy'}"][str(code)]
        p = frame.prediction.to_numpy()
        q = empirical_quantile(table["scenarios"], 0.75)
        np.testing.assert_allclose(
            np.maximum(p + q, 0), frame.target_inventory, atol=cfg["inventory_atol"]
        )
        if (
            not frame.support.eq(table["support"]).all()
            or not frame.fallback.eq(table["fallback"]).all()
        ):
            raise ValueError("Calibration provenance mismatch")
        for level in (0.8, 0.9, 0.95):
            radius = table["radii"][str(level)]
            suffix = str(round(level * 100))
            interval_error = max(
                interval_error,
                float(
                    np.abs(np.maximum(p - radius, 0) - frame[f"lower_{suffix}"]).max()
                ),
                float(np.abs(p + radius - frame[f"upper_{suffix}"]).max()),
            )
        for start in range(0, len(frame), 4096):
            block = frame.iloc[start : start + 4096]
            demand = np.maximum(
                block.prediction.to_numpy()[:, None]
                + np.asarray(table["scenarios"])[None, :],
                0,
            )
            available = block.available_inventory.to_numpy()[:, None]
            perf = performance(available, demand, 3.0, 1.0)
            cost_error = max(
                cost_error,
                float(np.abs(perf["cost"].mean(1) - block.expected_cost).max()),
            )
            np.testing.assert_allclose(
                perf["unmet"].mean(1),
                block.expected_shortage,
                atol=cfg["inventory_atol"],
            )
            np.testing.assert_allclose(
                perf["surplus"].mean(1),
                block.expected_surplus,
                atol=cfg["inventory_atol"],
            )
            np.testing.assert_allclose(
                (demand > available).mean(1),
                block.shortage_probability,
                atol=cfg["inventory_atol"],
            )
    if max(cost_error, interval_error) > cfg["inventory_atol"]:
        raise ValueError("Inventory or interval reconciliation failed")
    result["uncertainty_view"] = np.where(
        result.model == "A", "observed-sales", "fully unflagged demand proxy"
    )
    result["explanation"] = np.where(
        result.recommended_order == 0,
        "Eligible inventory meets the cost-optimal target.",
        "Order is the cost-optimal target less eligible inventory.",
    )
    result["detail_method"] = np.where(
        result.model == "A",
        "exact standardized linear contributions",
        "integrated gradients on demand",
    )
    result["historical_support_available"] = False
    return result, dict(
        order_error=float(np.abs(result.order_residual).max()),
        cost_error=cost_error,
        interval_error=interval_error,
    )


def generate(root):
    cfg = configuration(root)
    parent = root / "data/processed/explainability-v1"
    parent.mkdir(exist_ok=True)
    final = parent / "june06"
    inventory = root / INVENTORY / "final"
    verify_artifact(inventory)
    ridge = root / RIDGE
    lstm = root / LSTM
    verify_artifact(ridge)
    rb = verify_artifact(lstm)
    identity = dict(
        config_sha256=sha256(root / "configs/explainability.toml"),
        inventory_sha256=sha256(inventory / "manifest.json"),
        calibration_sha256=sha256(root / INVENTORY / "calibration/manifest.json"),
        reconstruction_sha256=sha256(root / SOURCE / "manifest.json"),
        ridge_sha256=sha256(ridge / "manifest.json"),
        lstm_sha256=sha256(lstm / "manifest.json"),
        implementation_sha256=hashlib.sha256(
            b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))
        ).hexdigest(),
    )
    if final.exists():
        if verify_artifact(final)["identity"] != identity:
            raise ValueError("Incompatible explanation checkpoint")
        return final
    check_memory_budget(
        capture_snapshot(), min_available_bytes=cfg["minimum_available_ram"]
    )
    started = time.perf_counter()
    torch.set_num_threads(1)
    members, predictors, panel, last = historical_inputs(root)
    indices, sample = representative(root, members, cfg)
    rows = pd.read_parquet(inventory / "recommendations.parquet")
    tables = json.loads((inventory / "calibrators.json").read_text())
    model = load_bundle(ridge / "model.joblib", GROUP_A).estimator
    weights = torch.load(lstm / "weights.pt", weights_only=True, map_location="cpu")
    neural = DemandLSTM(weights["hidden"])
    neural.load_state_dict(weights["weights"])
    neural.eval()
    sequence, calendar = batch(
        panel,
        np.full(len(members), len(panel)),
        np.arange(len(members)),
        weights["scale"],
        28,
    )
    # Bounded sample verification precedes full publication.
    sample_detail, sample_fidelity, sample_seconds = neural_details(
        neural, sequence, calendar, weights["scale"], sample, members, cfg
    )
    saved_b = rows.loc[rows.model == "DL-B"].reset_index(drop=True)
    saved_a = rows.loc[rows.model == "A"].reset_index(drop=True)
    if not saved_b[KEY].equals(members) or not saved_a[KEY].equals(members):
        raise ValueError("Published membership mismatch")
    deployed_b = predict(
        neural,
        panel,
        len(panel),
        np.arange(len(members)),
        weights["scale"],
        rb["identity"]["config"],
    )
    np.testing.assert_allclose(
        deployed_b,
        saved_b.prediction,
        rtol=cfg["prediction_rtol"],
        atol=cfg["prediction_atol"],
    )
    np.testing.assert_allclose(
        sample_fidelity.prediction,
        saved_b.prediction.iloc[sample],
        rtol=cfg["prediction_rtol"],
        atol=cfg["prediction_atol"],
    )
    sample_linear = contributions(model, predictors.loc[sample, list(GROUP_A)], GROUP_A)
    np.testing.assert_allclose(
        sample_linear["prediction"],
        saved_a.prediction.iloc[sample],
        rtol=cfg["prediction_rtol"],
        atol=cfg["prediction_atol"],
    )
    result = contributions(model, predictors.loc[:, list(GROUP_A)], GROUP_A)
    np.testing.assert_allclose(
        result["prediction"],
        saved_a.prediction,
        rtol=cfg["prediction_rtol"],
        atol=cfg["prediction_atol"],
    )
    np.testing.assert_allclose(result["residual"], 0, atol=cfg["linear_atol"])
    # Reuse sample attribution results for the larger representative subset.
    remaining = np.setdiff1d(indices, sample)
    detail, faith, seconds = neural_details(
        neural, sequence, calendar, weights["scale"], remaining, members, cfg
    )
    detail = pd.concat([sample_detail, detail], ignore_index=True)
    faith = pd.concat([sample_fidelity, faith], ignore_index=True)
    aligned = faith.merge(
        saved_b[KEY + ["prediction"]],
        on=KEY,
        suffixes=("_computed", "_saved"),
        validate="one_to_one",
    )
    np.testing.assert_allclose(
        aligned.prediction_computed,
        aligned.prediction_saved,
        rtol=cfg["prediction_rtol"],
        atol=cfg["prediction_atol"],
    )
    alt_detail, alt_faith, alt_seconds = neural_details(
        neural,
        sequence,
        calendar,
        weights["scale"],
        sample,
        members,
        cfg,
        "historical_mean",
    )
    detail = detail.merge(saved_b[KEY + ["cohort"]], on=KEY, validate="many_to_one")
    detail["absolute_contribution"] = detail.demand_contribution.abs()
    detail["positive"] = detail.demand_contribution > 0
    detail["negative"] = detail.demand_contribution < 0
    temporal = []
    for columns in [["lag_days"], ["cohort", "lag_days"]]:
        aggregated = detail.groupby(columns, as_index=False).agg(
            mean_absolute=("absolute_contribution", "mean"),
            mean_signed=("demand_contribution", "mean"),
            positive_rate=("positive", "mean"),
            negative_rate=("negative", "mean"),
            observations=("demand_contribution", "size"),
        )
        aggregated["aggregation"] = "-".join(columns)
        temporal.append(aggregated)
    neural_global = pd.concat(temporal, ignore_index=True)
    global_linear, global_error = global_ridge(root, members, indices, cfg)
    summary, verification = verify_inventory(rows, tables, cfg)
    latest = last[KEY + [SALE, DEMAND, STOCK, "lower_demand", "upper_demand"]].copy()
    latest = latest.rename(
        columns={
            SALE: "previous_observed_sales",
            DEMAND: "previous_reconstructed_demand",
            STOCK: "previous_flagged_hours",
            "lower_demand": "previous_lower_demand",
            "upper_demand": "previous_upper_demand",
        }
    )
    summary = summary.merge(latest, on=KEY, validate="many_to_one")
    source = root / SOURCE
    day = pd.Timestamp("2024-05-29")
    keys = members.iloc[sample]
    hourly = pd.read_parquet(
        source / "hourly.parquet", filters=[("local_date", "==", day)]
    ).merge(keys, on=KEY, validate="many_to_one")
    daily = pd.read_parquet(
        source / "daily.parquet", filters=[("local_date", "==", day)]
    ).merge(keys, on=KEY, validate="one_to_one")
    reconcile_hours(hourly, daily)
    scenario_rows = []
    for row in rows.merge(keys, on=KEY).itertuples(index=False):
        rec = tables[f"{row.model}-{'observed' if row.model == 'A' else 'proxy'}"][
            str(row.cohort)
        ]
        demand = np.maximum(row.prediction + np.asarray(rec["scenarios"]), 0)
        scenario = Scenario(
            stock=row.usable_stock,
            incoming=row.incoming_stock,
            shortage_cost=row.shortage_penalty,
            surplus_cost=row.surplus_penalty,
        )
        direct = optimize(demand, scenario, central=row.prediction)
        np.testing.assert_allclose(
            [direct.order, direct.expected_cost],
            [row.recommended_order, row.expected_cost],
            atol=cfg["inventory_atol"],
        )
        changes = [
            {"stock": 1.0},
            {"incoming": 0.5},
            {"shortage_cost": 1.0},
            {"shortage_cost": 5.0},
            {"capacity": 0.75},
            {"increment": 0.5},
            {"minimum_order": 0.5},
            {"maximum_order": 0.5},
        ]
        for item in counterfactual(demand, row.prediction, scenario, changes):
            scenario_rows.append(
                dict(
                    store_id=row.store_id,
                    product_id=row.product_id,
                    model=row.model,
                    **item,
                )
            )
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        summary.to_parquet(stage / "summaries.parquet", index=False)
        linear_records(members, result, GROUP_A).to_parquet(
            stage / "ridge-contributions.parquet", index=False
        )
        global_linear.to_csv(stage / "ridge-global.csv", index=False)
        detail.to_parquet(stage / "neural-contributions.parquet", index=False)
        faith.to_parquet(stage / "neural-fidelity.parquet", index=False)
        alt_detail.to_parquet(stage / "neural-alt-contributions.parquet", index=False)
        alt_faith.to_parquet(stage / "neural-alt-fidelity.parquet", index=False)
        hourly.to_parquet(stage / "reconstruction-hours.parquet", index=False)
        daily.to_parquet(stage / "reconstruction-daily.parquet", index=False)
        members.iloc[indices].to_parquet(
            stage / "representative-members.parquet", index=False
        )
        members.to_parquet(stage / "members.parquet", index=False)
        np.save(stage / "sequence.npy", sequence, allow_pickle=False)
        np.save(stage / "calendar.npy", calendar, allow_pickle=False)
        (stage / "scenarios.json").write_text(
            json.dumps(scenario_rows, indent=2, allow_nan=False)
        )
        neural_global.to_csv(stage / "neural-global.csv", index=False)
        manifest = dict(
            identity=identity,
            configuration=cfg,
            dataset_revision="01a4be637d72261d180f14a96c3c1aec8c0c1e1e",
            summary_rows=len(summary),
            ridge_details=len(members),
            ridge_feature_rows=len(members) * len(GROUP_A),
            neural_details=len(faith),
            neural_day_rows=len(detail),
            sample_details=len(sample),
            alternate_details=len(alt_faith),
            sample_seconds=sample_seconds,
            representative_additional_seconds=seconds,
            alternate_seconds=alt_seconds,
            linear_max_residual=float(np.abs(result["residual"]).max()),
            linear_global_max_residual=global_error,
            linear_prediction_max_error=float(
                np.abs(result["prediction"] - saved_a.prediction).max()
            ),
            neural_prediction_max_error=float(
                np.abs(aligned.prediction_computed - aligned.prediction_saved).max()
            ),
            neural_full_prediction_max_error=float(
                np.abs(deployed_b - saved_b.prediction).max()
            ),
            ig_failed=int((~faith.passed).sum()),
            ig_max_residual=float(faith.residual.abs().max()),
            ig_alt_failed=int((~alt_faith.passed).sum()),
            inventory=verification,
            sample_membership_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
            ridge_coefficients=dict(zip(GROUP_A, model.coef_.tolist(), strict=True)),
            seconds=time.perf_counter() - started,
            peak_rss=capture_snapshot().tree_rss_bytes,
            software=dict(
                python=platform.python_version(),
                numpy=np.__version__,
                torch=torch.__version__,
            ),
            physical={p.name: sha256(p) for p in stage.iterdir()},
        )
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(final)
    return final

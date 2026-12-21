"""Chronological development residual diagnostics and paired inventory simulation."""

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from freshmind.data.acquisition import sha256
from freshmind.features.history import CATEGORY, KEY, SALE, STOCK
from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget
from freshmind.reconstruction.evaluation import aligned_predictions
from freshmind.reconstruction.forecasting import KEY_DATE
from freshmind.reconstruction.loading import DATES, verify_artifact
from freshmind.reconstruction.pipeline import DEMAND, sample_indices

from .calibration import SOURCE, configuration
from .inventory import performance
from .uncertainty import calibrate, cohort_codes, empirical_quantile, intervals

POLICIES = ("MA7-point", "A-point", "DL-B-point", "A-optimized", "DL-B-optimized")
WORLDS = (SALE, "unflagged_proxy", DEMAND, "lower_demand", "upper_demand")


def diagnostic(point, actual, cohort, table, levels):
    rows = []
    for code in range(9):
        ix = cohort == code
        if not ix.any():
            continue
        p = point[ix]
        y = actual[ix]
        rec = table[str(code)]
        for level in levels:
            lo, hi = intervals(p, rec, level)
            width = hi - lo
            rows.append(
                dict(
                    cohort=code,
                    level=level,
                    count=len(y),
                    hits=int(((y >= lo) & (y <= hi)).sum()),
                    width_sum=float(width.sum()),
                    median_width=float(np.median(width)),
                    support=rec["support"],
                )
            )
    return rows


def aggregate(actual, available, order, cu, co, mask):
    y = actual[mask]
    q = order[mask]
    p = performance(available[mask], y, cu, co)
    return np.array(
        [
            len(y),
            y.sum(),
            p["fulfilled"].sum(),
            p["unmet"].sum(),
            p["surplus"].sum(),
            q.sum(),
            (p["unmet"] > 0).sum(),
            p["shortage_cost"].sum(),
            p["surplus_cost"].sum(),
            p["cost"].sum(),
        ],
        dtype=float,
    )


def simulate(root, scope):
    cfg = configuration(root)
    source = root / SOURCE
    rm = verify_artifact(source)
    parent = root / "data/processed/inventory-v1"
    parent.mkdir(exist_ok=True)
    output = parent / f"simulation-{scope}"
    identity = dict(
        config_sha256=sha256(root / "configs/inventory_optimization.toml"),
        source_sha256=sha256(source / "manifest.json"),
        implementation_sha256=sha256(Path(__file__)),
        scope=scope,
    )
    if output.exists():
        if verify_artifact(output)["identity"] != identity:
            raise ValueError("Incompatible simulation")
        return output
    check_memory_budget(
        capture_snapshot(), min_available_bytes=cfg["minimum_available_ram"]
    )
    base = root / "data/processed/baselines-v1" / rm["lineage"]["phase7_baseline_run"]
    verify_artifact(base)
    members = pd.read_parquet(base / "membership.parquet", columns=KEY)
    indices = (
        sample_indices(root, members) if scope == "sample" else np.arange(len(members))
    )
    members = members.iloc[indices].reset_index(drop=True)
    prior = (
        root
        / "data/processed/ml-full-population/development-causal-replay-v1-cf5bd6e68f94"
    )
    neural = root / "data/processed/deep-learning-v1"
    features = root / "data/processed/ml-v1/development-causal-replay-v1"
    verify_artifact(features)
    histories = {
        key: []
        for key in [(m, v) for m in ("A", "DL-B") for v in ("observed", "proxy")]
    }
    totals = {}
    diagnostics = []
    date_totals = []
    started = time.perf_counter()
    peak = 0
    scenarios = sorted(
        set(
            [
                (r, cfg["default_stock"], cfg["default_incoming"])
                for r in cfg["cost_ratios"]
            ]
            + [
                (cfg["shortage_cost"], s, i)
                for s in cfg["stock_levels"]
                for i in cfg["incoming_levels"]
            ]
        )
    )
    default = (cfg["shortage_cost"], cfg["default_stock"], cfg["default_incoming"])
    with (
        pq.ParquetFile(source / "daily.parquet") as daily,
        pq.ParquetFile(features / "predictors.parquet") as predictors,
    ):
        for fold, cutoff in ((1, 41), (2, 48), (3, 55)):
            forecasts = {}
            for name, unit in [
                ("A", prior / f"fold-{fold}-A-ridge"),
                ("DL-B", neural / f"development-DL-B-fold-{fold}"),
            ]:
                verify_artifact(unit)
                forecasts[name] = pd.read_parquet(
                    unit / "predictions.parquet", columns=[*KEY_DATE, "prediction"]
                )
            for day in range(cutoff + 1, cutoff + 8):
                date = DATES[day]
                actual = (
                    daily.read_row_group(day)
                    .to_pandas()
                    .iloc[indices]
                    .reset_index(drop=True)
                )
                previous = (
                    daily.read_row_group(day - 1)
                    .to_pandas()
                    .iloc[indices]
                    .reset_index(drop=True)
                )
                feat = (
                    predictors.read_row_group(
                        day - 1,
                        columns=[*KEY_DATE, "sales_mean_28", "stockout_fraction_28"],
                    )
                    .to_pandas()
                    .iloc[indices]
                    .reset_index(drop=True)
                )
                keys = members.assign(target_date=date)
                if (
                    not actual[KEY].equals(members)
                    or not feat[KEY_DATE].equals(keys)
                    or not previous[KEY].equals(members)
                ):
                    raise ValueError("Development alignment failure")
                forecasts["MA7"] = pd.read_parquet(
                    base / "predictions.parquet",
                    columns=[*KEY_DATE, "prediction"],
                    filters=[("model", "==", "ma7"), ("target_date", "==", date)],
                )
                points = {}
                for name, frame in forecasts.items():
                    selected = keys.merge(
                        frame.loc[frame.target_date == date],
                        on=KEY_DATE,
                        validate="one_to_one",
                    )
                    points[name] = aligned_predictions(selected, keys)
                y = actual[SALE].to_numpy()
                unflagged = actual[STOCK].to_numpy() == 0
                code = cohort_codes(
                    feat.sales_mean_28.to_numpy(), feat.stockout_fraction_28.to_numpy()
                )
                if day >= 42 + cfg["development_warmup_days"]:
                    tables = {}
                    for key, history in histories.items():
                        residual = np.concatenate([v for v, c in history])
                        groups = np.concatenate([c for v, c in history])
                        tables[key] = calibrate(
                            residual,
                            groups,
                            cfg["minimum_support"],
                            cfg["coverage_levels"],
                            cfg["scenario_count"],
                        )
                        name, view = key
                        mask = unflagged if view == "proxy" else np.ones(len(y), bool)
                        diagnostics.extend(
                            dict(row, date=str(date.date()), model=name, view=view)
                            for row in diagnostic(
                                points[name][mask],
                                y[mask],
                                code[mask],
                                tables[key],
                                cfg["coverage_levels"],
                            )
                        )
                    primary = {
                        "A": tables["A", "observed"],
                        "DL-B": tables["DL-B", "proxy"],
                    }
                    for ratio, stock, incoming in scenarios:
                        orders = {
                            name + "-point": np.maximum(point - stock - incoming, 0)
                            for name, point in points.items()
                        }
                        for name, table in primary.items():
                            residual_quantile = np.array(
                                [
                                    empirical_quantile(
                                        table[str(c)]["scenarios"],
                                        ratio / (ratio + cfg["surplus_cost"]),
                                    )
                                    for c in range(9)
                                ]
                            )
                            orders[name + "-optimized"] = np.maximum(
                                points[name]
                                + residual_quantile[code]
                                - stock
                                - incoming,
                                0,
                            )
                        for world in WORLDS:
                            demand = (
                                y
                                if world == "unflagged_proxy"
                                else actual[world].to_numpy()
                            )
                            eligible = (
                                unflagged
                                if world == "unflagged_proxy"
                                else np.ones(len(y), bool)
                            )
                            cohorts = {"all": eligible}
                            if (ratio, stock, incoming) == default:
                                for c in range(9):
                                    cohorts[f"history_{c}"] = eligible & (code == c)
                                for c in previous[CATEGORY].unique():
                                    cohorts[f"category_{c:g}"] = eligible & (
                                        previous[CATEGORY].to_numpy() == c
                                    )
                                cohorts.update(
                                    prior_insufficient=eligible
                                    & (previous.insufficient_hours.to_numpy() > 0),
                                    prior_supported=eligible
                                    & (previous.insufficient_hours.to_numpy() == 0),
                                    **{
                                        "weekend"
                                        if date.dayofweek >= 5
                                        else "weekday": eligible
                                    },
                                )
                            for name, order in orders.items():
                                for cohort, mask in cohorts.items():
                                    values = aggregate(
                                        demand,
                                        stock + incoming + order,
                                        order,
                                        ratio,
                                        cfg["surplus_cost"],
                                        mask,
                                    )
                                    key = (name, world, ratio, stock, incoming, cohort)
                                    totals[key] = totals.get(key, 0) + values
                                    if (
                                        cohort == "all"
                                        and (ratio, stock, incoming) == default
                                    ):
                                        date_totals.append(
                                            dict(
                                                date=str(date.date()),
                                                policy=name,
                                                world=world,
                                                cost=values[-1],
                                            )
                                        )
                for name in ("A", "DL-B"):
                    residual = y - points[name]
                    histories[name, "observed"].append((residual, code))
                    histories[name, "proxy"].append(
                        (residual[unflagged], code[unflagged])
                    )
                snapshot = capture_snapshot()
                check_memory_budget(snapshot, min_available_bytes=0)
                peak = max(peak, snapshot.tree_rss_bytes)
                print(f"{scope} simulation {date.date()}", flush=True)
    columns = [
        "targets",
        "demand",
        "fulfilled",
        "shortage",
        "surplus",
        "order",
        "shortage_count",
        "shortage_cost",
        "surplus_cost",
        "total_cost",
    ]
    rows = [
        dict(
            zip(columns, v, strict=True),
            **dict(
                zip(
                    ["policy", "world", "ratio", "stock", "incoming", "cohort"],
                    k,
                    strict=True,
                )
            ),
        )
        for k, v in totals.items()
    ]
    report = pd.DataFrame(rows)
    report["fill_rate"] = report.fulfilled / report.demand.replace(0, np.nan)
    report["shortage_frequency"] = report.shortage_count / report.targets.replace(
        0, np.nan
    )
    report["cost_per_target"] = report.total_cost / report.targets.replace(0, np.nan)
    group = ["world", "ratio", "stock", "incoming", "cohort"]
    reference = report.loc[report.policy == "A-point", group + ["total_cost"]].rename(
        columns={"total_cost": "reference_cost"}
    )
    report = report.merge(reference, on=group, validate="many_to_one")
    report["relative_cost_change"] = (
        100
        * (report.total_cost - report.reference_cost)
        / report.reference_cost.replace(0, np.nan)
    )
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        report.to_csv(stage / "metrics.csv", index=False)
        pd.DataFrame(diagnostics).to_csv(stage / "diagnostics.csv", index=False)
        pd.DataFrame(date_totals).to_csv(stage / "date-costs.csv", index=False)
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    identity=identity,
                    series_count=len(members),
                    warmup_days=cfg["development_warmup_days"],
                    scored_days=21 - cfg["development_warmup_days"],
                    seconds=time.perf_counter() - started,
                    peak_rss=peak,
                    physical={p.name: sha256(p) for p in stage.iterdir()},
                ),
                indent=2,
            )
        )
        stage.rename(output)
    return output

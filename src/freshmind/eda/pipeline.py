"""Stream development-period batches and collect small exposure-weighted tables."""

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from freshmind.data.schema import IDS, WEATHER
from freshmind.data.validation import matrix
from freshmind.eda.loading import LIMIT, START, batches, verify
from freshmind.eda.statistics import (
    Hourly,
    calendar,
    correlations,
    describe,
    frequencies,
    grouped,
    hours,
    intermittency,
    severity,
    summarize,
)

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
PAIR = ["store_id", "product_id"]


def unpack(batch):
    names = [
        n for n in batch.schema.names if n not in ("hours_sale", "hours_stock_status")
    ]
    frame = (
        batch.select(names)
        .to_pandas()
        .rename(columns={"sale_amount": "daily", "stock_hour6_22_cnt": "flags"})
    )
    sales = hours(matrix(batch["hours_sale"])[0])
    flags = hours(matrix(batch["hours_stock_status"])[0])
    frame["sales"] = sales.sum(axis=1)
    frame["flagged_hours"] = frame["flags"]
    frame["weekday"], frame["weekend"] = calendar(frame.dt)
    frame["state"] = severity(frame["flags"].to_numpy())
    frame["band"] = np.select(
        [frame.discount < 0.8, frame.discount < 1, frame.discount == 1],
        ["below 0.8", "0.8 to <1", "1 (reference)"],
        default="above 1",
    )
    return frame, sales, flags


def sample_detail(frame):
    rows = []
    for key, g in frame.sort_values("dt").groupby(PAIR):
        for cohort, part in (("all", g), ("stocked", g[g["flags"] == 0])):
            rows.append(
                dict(
                    zip(PAIR, key, strict=True),
                    cohort=cohort,
                    **intermittency(part.sales, part.dt),
                )
            )
    profiles = pd.DataFrame(rows)
    pairs = frame.groupby(PAIR).agg(
        volume=("sales", "sum"),
        flagged=("flags", "sum"),
        zero=("sales", lambda s: (s == 0).sum()),
    )
    criteria = {
        "highest volume": ("volume", False),
        "lowest volume": ("volume", True),
        "most flagged": ("flagged", False),
        "least flagged": ("flagged", True),
        "most zero days": ("zero", False),
    }
    examples = []
    for name, (col, ascending) in criteria.items():
        key = pairs.sort_values(col, ascending=ascending, kind="stable").index[0]
        g = frame[(frame.store_id == key[0]) & (frame.product_id == key[1])].copy()
        examples.append(
            g.assign(example=name)[["example", *PAIR, "dt", "sales", "flags"]]
        )
    # Require a stocked comparator in each store, product, weekday and activity stratum.
    match = (
        frame.groupby([*PAIR, "weekday", "activity_flag", "state"])
        .sales.agg(["mean", "size"])
        .unstack("state")
    )
    contrasts = []
    for state in ("partial", "full"):
        if ("mean", state) not in match or ("mean", "unflagged") not in match:
            continue
        valid = match.dropna(subset=[("mean", state), ("mean", "unflagged")])
        if len(valid):
            diff = valid["mean", state] - valid["mean", "unflagged"]
            contrasts.append(
                dict(
                    state=state,
                    strata=len(diff),
                    pairs=len(diff.groupby(level=PAIR)),
                    exposed_days=int(valid["size", state].sum()),
                    reference_days=int(valid["size", "unflagged"].sum()),
                    difference=diff.groupby(level=PAIR).mean().mean(),
                )
            )
    return (
        profiles,
        pd.concat(examples, ignore_index=True),
        pd.DataFrame(
            contrasts,
            columns=[
                "state",
                "strata",
                "pairs",
                "exposed_days",
                "reference_days",
                "difference",
            ],
        ),
    )


def merge_parts(parts):
    combined = pd.concat(parts)
    return combined.groupby(level=list(range(combined.index.nlevels)), sort=True).sum()


def analyze(root: Path, scope="development", cutoff=LIMIT, batch_size=10000, seed=42):
    """Use all eligible series for aggregate tables and the pinned sample for trajectories."""
    if (
        scope not in ("sample", "development")
        or not START <= cutoff <= LIMIT
        or batch_size < 1
    ):
        raise ValueError("Invalid scope, cutoff or batch size")
    contract = verify(root, seed)
    paths = contract["paths"]
    sample = pd.concat(
        [unpack(b)[0] for b in batches(paths[1], paths, cutoff, batch_size)],
        ignore_index=True,
    )
    hourly = Hourly()
    freq = defaultdict(Counter)
    parts = defaultdict(list)
    catalog = set()
    unusual = set()
    periods = {
        "series": PAIR,
        "date": ["dt"],
        "weekday": ["weekday"],
        "severity": ["flagged_hours"],
        "state": ["state"],
        "discount": ["band"],
        "activity": ["activity_flag"],
        "holiday": ["holiday_flag"],
        "holiday_weekday": ["weekday", "holiday_flag"],
        "context_category": ["first_category_id", "holiday_flag", "activity_flag"],
        "city_category": ["city_id", "dt", "first_category_id"],
    }
    index = 1 if scope == "sample" else 0
    for i, b in enumerate(batches(paths[index], paths, cutoff, batch_size)):
        f, y, s = unpack(b)
        hourly.update(y, s, f.weekday.to_numpy())
        for name in ["daily", "sales", "flags", "discount", *WEATHER]:
            freq[name].update(frequencies(f[name]))
        catalog.update(
            f[list(IDS)].drop_duplicates().itertuples(index=False, name=None)
        )
        unusual.update(
            f.loc[f.discount > 1, PAIR]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        for name, by in periods.items():
            parts[name].append(grouped(f, by))
        cols = ["city_id", "dt"]
        parts["weather_sum"].append(f.groupby(cols)[list(WEATHER)].sum())
        if i % 24 == 23:
            for name, items in parts.items():
                parts[name] = [merge_parts(items)]
    totals = {name: merge_parts(items) for name, items in parts.items()}
    mapping = pd.DataFrame(sorted(catalog), columns=IDS)
    series = (
        totals.pop("series")
        .reset_index()
        .merge(mapping, on=PAIR, validate="one_to_one")
    )
    segments = []
    for name in IDS:
        raw = series.groupby(name)[
            ["n", "daily", "sales", "sq", "zero", "flags", "any_flag"]
        ].sum()
        t = summarize(raw)
        t["stores"] = series.groupby(name).store_id.nunique()
        t["products"] = series.groupby(name).product_id.nunique()
        t["sample_median"] = sample.groupby(name).sales.median()
        t["sample_n"] = sample.groupby(name).size()
        segments.append(t.rename_axis("id").reset_index().assign(level=name))
    frames = {
        k: summarize(v).reset_index() for k, v in totals.items() if k != "weather_sum"
    }
    city = totals["city_category"].groupby(level=["city_id", "dt"]).sum()
    weather = summarize(city).join(totals["weather_sum"].div(city.n, axis=0))
    weather = weather.rename(columns={"mean": "mean_sales", "sd": "sales_sd"})
    variables = [*WEATHER, "mean_sales", "sales_sd", "flag_pct"]
    frames["pearson"] = correlations(weather[variables], "pearson")
    frames["spearman"] = correlations(weather[variables], "spearman")
    weather = weather.reset_index()
    frames["weather"] = weather
    # Each category-specific association gives each contributing city-date one vote.
    cc = frames.pop("city_category").merge(
        weather[["city_id", "dt", *WEATHER]], on=["city_id", "dt"]
    )
    assoc = []
    for cat, g in cc.groupby("first_category_id"):
        for var in WEATHER:
            r = correlations(g[[var, "mean", "sd", "flag_pct"]], "spearman")
            assoc.append(
                dict(
                    category=cat,
                    weather=var,
                    city_dates=len(g),
                    dates=g.dt.nunique(),
                    sales_rho=r.at[var, "mean"],
                    sd_rho=r.at[var, "sd"],
                    stockout_rho=r.at[var, "flag_pct"],
                )
            )
    frames["weather_category"] = pd.DataFrame(assoc)
    frames["segments"] = pd.concat(segments, ignore_index=True)
    frames["profiles"], frames["examples"], frames["matched"] = sample_detail(sample)
    freq["positive_sales"] = Counter({k: v for k, v in freq["sales"].items() if k > 0})
    frames["statistics"] = pd.DataFrame(
        {k: describe(v) for k, v in freq.items()}
    ).T.rename_axis("measure")
    frames["distribution"] = pd.DataFrame(
        sorted(freq["sales"].items()), columns=["value", "count"]
    )
    frames["runs"] = pd.DataFrame({"hours": np.arange(1, 17), "runs": hourly.runs[1:]})
    frames["hour"] = pd.DataFrame(
        {
            "weekday": np.repeat(np.arange(7), 16),
            "hour": np.tile(np.arange(6, 22), 7),
            **{
                k: getattr(hourly, k).ravel()
                for k in (
                    "sales",
                    "count",
                    "flag",
                    "flag_sales",
                    "positive_flagged",
                    "zero_unflagged",
                )
            },
        }
    )
    n = int(frames["date"].n.sum())
    days = len(frames["date"])
    if (
        n != len(mapping) * days
        or hourly.count.sum() != n * 16
        or len(sample) != 100 * days
    ):
        raise ValueError("Development denominator mismatch")
    window_total = frames["date"].sales.sum()
    for dimension in ("weekday", "state", "discount", "activity", "holiday"):
        table = frames[dimension]
        if table.n.sum() != n or not np.isclose(table.sales.sum(), window_total):
            raise ValueError(f"Exposure or sales mismatch in {dimension}")
    if not np.isclose(hourly.sales.sum(), window_total) or (
        np.arange(17) @ hourly.runs != hourly.flag.sum()
        or hourly.flag.sum() != frames["date"]["flags"].sum()
        or hourly.positive_flagged.sum() > hourly.flag.sum()
    ):
        raise ValueError("Hourly sales, episode lengths or flagged exposure disagree")
    return {
        "meta": dict(
            scope=scope,
            start=START,
            cutoff=cutoff,
            n=n,
            days=days,
            series=len(mapping),
            sample_n=len(sample),
            seed=seed,
            batch_size=batch_size,
            revision=contract["revision"],
            train_checksum=contract["train_checksum"],
            sample_checksum=contract["sample_checksum"],
            unusually_priced_stores=len({x for x, _ in unusual}),
            unusually_priced_products=len({y for _, y in unusual}),
            references=contract["references"],
        ),
        **frames,
    }


def fingerprint(result):
    """Hash deterministic numerical tables independently of execution metadata."""
    digest = hashlib.sha256()
    for key, frame in sorted(result.items()):
        if key != "meta":
            digest.update(key.encode())
            digest.update(
                frame.to_csv(float_format="%.12g", lineterminator="\n").encode()
            )
    return digest.hexdigest()

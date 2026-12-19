"""Additive forecast-error components for matched, volume-weighted comparisons."""

import numpy as np
import pandas as pd

from freshmind.forecasting.baselines import MODELS, frozen_schedule


def components(actual, predicted):
    y = np.asarray(actual, dtype=float)
    f = np.asarray(predicted, dtype=float)
    if y.shape != f.shape or np.isinf(y).any() or np.isinf(f).any():
        raise ValueError("Misaligned or infinite scoring values")
    if ((np.isfinite(y) & (y < 0)).any()) or ((np.isfinite(f) & (f < 0)).any()):
        raise ValueError("Observed sales and forecasts must be nonnegative")
    valid = np.isfinite(y) & np.isfinite(f)
    err = np.where(valid, f - y, 0)
    nonzero = valid & (y != 0)
    return pd.DataFrame(
        dict(
            targets=np.ones(len(y), dtype=int),
            matched=valid.astype(int),
            available=np.isfinite(f).astype(int),
            missing_labels=np.isnan(y).astype(int),
            actual=np.where(valid, y, 0),
            actual_abs=np.where(valid, abs(y), 0),
            predicted=np.where(valid, f, 0),
            ae=abs(err),
            se=err**2,
            error=err,
            ape=np.divide(abs(err), abs(y), out=np.zeros(len(y)), where=nonzero),
            nonzero=nonzero.astype(int),
            zero=(valid & (y == 0)).astype(int),
        )
    )


def metrics(totals):
    t = totals.copy()
    n = t.matched.replace(0, np.nan)
    t["mae"] = t.ae / n
    t["rmse"] = np.sqrt(t.se / n)
    t["wape"] = 100 * t.ae / t.actual_abs.replace(0, np.nan)
    t["mape"] = 100 * t.ape / t.nonzero.replace(0, np.nan)
    t["bias"] = t.error / n
    t["coverage_pct"] = 100 * t.available / t.targets.replace(0, np.nan)
    t["excluded"] = t.targets - t.matched
    t["undefined_reason"] = np.select(
        [t.matched == 0, t.actual_abs == 0, t.nonzero == 0],
        [
            "no matched observations",
            "zero actual volume; no nonzero actuals",
            "no nonzero actuals",
        ],
        default="",
    )
    if "fallback" in t:
        t["fallback_pct"] = 100 * t.fallback / t.available.replace(0, np.nan)
    return t


def summarize(actual, predicted):
    return metrics(components(actual, predicted).sum().to_frame().T).iloc[0].to_dict()


def score_day(predictions, labels, bands, prior_flags, target, fold):
    """Align by key after forecasts have been persisted. Return additive strata."""
    scheduled = {day: number for number, day in frozen_schedule()}
    if scheduled.get(target) != fold or set(predictions) != set(MODELS):
        raise ValueError("Invalid fold date or baseline set")
    idx = next(iter(predictions.values())).index
    if (
        idx.names != ["store_id", "product_id"]
        or not labels.index.is_unique
        or labels.index.names != idx.names
        or len(bands) != len(idx)
        or len(prior_flags) != len(idx)
        or any(
            not p.index.equals(idx) or not p.index.is_unique
            for p in predictions.values()
        )
    ):
        raise ValueError("Duplicate or misaligned scoring keys")
    labels = labels.reindex(idx)
    y = labels.observed_sales_window
    flags = labels.stockout_hours_window
    if (~flags.dropna().between(0, 16)).any() or (
        flags.dropna() != flags.dropna().astype(int)
    ).any():
        raise ValueError("Invalid target stockout hours")
    common = y.notna() & np.logical_and.reduce(
        [p.available for p in predictions.values()]
    )
    groups = dict(
        stockout=np.select(
            [flags == 0, flags == 16, flags.between(1, 15)],
            ["unflagged", "fully_flagged", "partial"],
            default="missing",
        ),
        sales=np.select([y == 0, y > 0], ["zero", "nonzero"], default="missing"),
        calendar="weekend" if target.weekday() >= 5 else "weekday",
        volume=bands,
        prior_exposure=np.select(
            [prior_flags == 0, prior_flags > 0],
            ["unflagged", "flagged"],
            default="unknown",
        ),
        product=idx.get_level_values("product_id").astype(str),
    )
    common_strata = {
        "fold": np.full(len(idx), str(fold), dtype=object),
        "date": np.full(len(idx), str(target), dtype=object),
        "stockout": groups["stockout"],
        "sales": groups["sales"],
        "calendar": np.full(
            len(idx), "weekend" if target.weekday() >= 5 else "weekday", dtype=object
        ),
        "volume": bands,
        "product": groups["product"],
    }
    common_mask = common.to_numpy()
    pieces = []
    for model, p in predictions.items():
        c = components(y, p.prediction)
        c["fallback"] = (p.available & p.effective_method.ne(model)).to_numpy(dtype=int)
        exclusion_reason = np.select(
            [y.isna(), ~p.available],
            [
                "missing_target_label",
                "forecast_unavailable:" + p.fallback_reason.astype(str),
            ],
            default="scored",
        )
        excluded = (
            c.loc[exclusion_reason != "scored"]
            .groupby(exclusion_reason[exclusion_reason != "scored"], sort=True)
            .sum()
        )
        if not excluded.empty:
            pieces.append(
                excluded.rename_axis("group")
                .reset_index()
                .assign(model=model, family="exclusion")
            )
        strata = dict(
            all="all",
            fold=str(fold),
            date=str(target),
            **groups,
            support=np.select(
                [p.full_support, p.support > 0], ["full", "partial"], default="missing"
            ),
            method=p.effective_method.to_numpy(),
        )
        for family, keys in strata.items():
            g = c.groupby(np.broadcast_to(keys, len(c)), sort=True).sum()
            pieces.append(
                g.rename_axis("group").reset_index().assign(model=model, family=family)
            )
        common_sum = c.loc[common.to_numpy()].sum()
        pieces.append(
            pd.DataFrame([common_sum]).assign(group="all", model=model, family="common")
        )
        common_frame = c.loc[common_mask]
        for family, values in common_strata.items():
            subset = common_frame.groupby(
                np.asarray(values)[common_mask], sort=True
            ).sum()
            pieces.append(
                subset.rename_axis("group")
                .reset_index()
                .assign(model=model, family=f"common_{family}")
            )
        # Paired differences relative to persistence on identical targets.
        ref = predictions["persistence"].prediction
        diff = (p.prediction - y).abs() - (ref - y).abs()
        paired = c.loc[common.to_numpy()].sum().to_frame().T
        paired["paired_delta_sum"] = diff[common].sum()
        pieces.append(
            paired.assign(group=str(target), model=model, family="paired_date")
        )
    return pd.concat(pieces, ignore_index=True)

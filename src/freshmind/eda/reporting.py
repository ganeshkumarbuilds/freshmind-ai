"""Generate portfolio reports from the same validated tables used by the figures."""

from pathlib import Path

import numpy as np
import pandas as pd

from .pipeline import DAY_NAMES, fingerprint
from .statistics import ratio
from .visualization import FIGURES, filename, ranked


def number(x, digits=3):
    return f"{x:,.{digits}f}" if pd.notna(x) else "undefined"


def table(frame, digits=3):
    def cell(x):
        if pd.isna(x):
            return "—"
        if isinstance(x, (float, np.floating)):
            return number(x, digits)
        if isinstance(x, (int, np.integer)):
            return f"{x:,}"
        return str(x)

    rows = [list(frame.columns), ["---"] * len(frame.columns)]
    rows.extend(
        [cell(x) for x in row] for row in frame.itertuples(index=False, name=None)
    )
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def insights(r):
    m = r["meta"]
    n = m["n"]
    h = r["hour"].groupby("hour").sum()
    avg = h.sales / h["count"]
    peak, low = avg.idxmax(), avg.idxmin()
    w = r["weekday"]

    def mean_week(mask):
        return (
            w.loc[mask, "sales"].sum() / w.loc[mask, "n"].sum()
            if mask.any()
            else np.nan
        )

    weekend = mean_week(w.weekday >= 5)
    weekday = mean_week(w.weekday < 5)
    s = r["statistics"].loc["sales"]
    flagged = h.flag.sum()
    positive = h.positive_flagged.sum()
    runs = r["runs"]
    episodes = runs.runs.sum()
    p = (
        r["segments"]
        .query("level == 'product_id'")
        .sort_values("sales", ascending=False)
    )
    top = p.head(10).sales.sum() / p.sales.sum() * 100
    unusual = r["discount"].query("band == 'above 1'").n.sum()
    act = r["activity"].set_index("activity_flag")["mean"]
    weather = r["spearman"].at["precpt", "mean_sales"]
    inter = r["profiles"].query("cohort == 'all'")
    stocked = r["profiles"].query("cohort == 'stocked'")
    lumpy = (inter.profile == "lumpy").sum()
    return [
        (
            "How large is a typical sales day?",
            f"The median is {s['median']:.3f} normalized units and the mean is {s['mean']:.3f} across {n:,} store–product days. {s.zero_pct:.2f}% record zero selling-window sales.",
            "High-volume observations can pull the mean upward.",
            "Assortment and availability both shape the distribution.",
            "Review the upper tail by item and store before selecting a baseline.",
            "Exact for this prefix. Unfulfilled requests are unobserved.",
        ),
        (
            "When is selling activity highest?",
            f"Mean fulfilled sales per store–product hour peak at {peak:02d}:00 ({avg[peak]:.4f}) and reach their minimum at {low:02d}:00 ({avg[low]:.4f}).",
            "Staff can use these hours to investigate shelf availability.",
            "Opening patterns, replenishment and customer timing are intertwined.",
            "Check shelf and delivery logs around these hours.",
            "Pooled across the selling window and all eligible dates.",
        ),
        (
            "Do weekends look different?",
            f"Weekend sales average {number(weekend)} per store–product day, versus {number(weekday)} on weekdays. The groups contain {int(w.loc[w.weekday >= 5, 'n'].sum()):,} and {int(w.loc[w.weekday < 5, 'n'].sum()):,} days.",
            "Weekly timing is a candidate for future baseline comparisons.",
            "Holidays and promotions may differ by weekday.",
            "Compare like weekdays in the future chronological folds.",
            "The short history cannot establish annual seasonality.",
        ),
        (
            "How much of the selling day is flagged?",
            f"{int(flagged):,} of {16 * n:,} selling hours are flagged ({100 * flagged / (16 * n):.2f}%). The early eight hours average {100 * h.flag.iloc[:8].sum() / h['count'].iloc[:8].sum():.2f}% and the late eight {100 * h.flag.iloc[8:].sum() / h['count'].iloc[8:].sum():.2f}%.",
            "Availability exposure varies over a day.",
            "Demand peaks can deplete stock and supply timing can change availability.",
            "Investigate the timing of replenishment relative to flagged periods.",
            "Binary records cannot resolve changes inside an hour.",
        ),
        (
            "Do flags correspond to complete absence of sales?",
            f"{int(positive):,} of {int(flagged):,} flagged hours record positive sales ({number(100 * ratio(positive, flagged), 2)}%). {int(h.zero_unflagged.sum()):,} unflagged hours record zero.",
            "A flag can coincide with partial fulfillment.",
            "The annotation time and order timestamps may differ.",
            "Ask the publisher how partial-hour depletion is encoded.",
            "A fully flagged day gives no direct measurement of actual demand.",
        ),
        (
            "How long do uninterrupted flags last?",
            f"{int(episodes):,} within-day runs average {number(ratio((runs.hours * runs.runs).sum(), episodes), 2)} hours. {int(runs.loc[runs.hours == 16, 'runs'].sum()):,} cover all 16 selling hours.",
            "Duration matters when designing future masking experiments.",
            "A closed-hour boundary truncates a longer underlying event.",
            "Use observed training run lengths to design later sensitivity tests.",
            "Episodes end at 22:00 for this calculation.",
        ),
        (
            "Is volume concentrated in a few products?",
            f"The top 10 of {len(p):,} observed products account for {top:.2f}% of normalized window sales. Product {int(p.iloc[0].id)} contributes {p.iloc[0].sales:,.2f} across {int(p.iloc[0].n):,} observed days.",
            "A handful of products may dominate volume-weighted metrics.",
            "Broader store distribution increases total volume.",
            "Compare total and per-exposure rankings side by side.",
            "These anonymized volumes do not measure profitability or efficiency.",
        ),
        (
            "How do campaign labels relate to sales?",
            f"Mean window sales are {number(act.get(1))} on activity days and {number(act.get(0))} on other days. {int(unusual):,} discount factors exceed one, across {m['unusually_priced_stores']} stores and {m['unusually_priced_products']} products.",
            "Campaign periods warrant separate comparisons.",
            "Campaigns may target products or dates already expected to sell differently.",
            "Verify unusual price-factor definitions before interpretation.",
            "The observational comparison cannot isolate a promotion effect.",
        ),
        (
            "Does precipitation track sales across city-dates?",
            f"Spearman correlation with mean window sales is {number(weather)} across {len(r['weather']):,} city-dates on {m['days']} distinct dates.",
            "Weather may help characterize context for a later test.",
            "City, weekday and assortment also differ. Successive days can be correlated.",
            "Inspect category-specific and within-city patterns in chronological validation.",
            "Repeated store-product weather readings do not provide independent replications.",
        ),
        (
            "How often are sampled sales intermittent?",
            f"Of 100 sampled series, {lumpy} meet the exploratory lumpy criteria on all dates. {int((stocked.profile == 'insufficient').sum())} have insufficient support under the fully stocked restriction ({m['sample_n']:,} sample rows before filtering).",
            "The availability rule changes which histories support a classification.",
            "Sparse sales can reflect limited availability as well as purchasing frequency.",
            "Carry support counts and compare availability cohorts in future experiments.",
            "Both classifications describe recorded sales in the existing seed-42 sample.",
        ),
    ]


def write_reports(r, directory: Path, figures: bool):
    m = r["meta"]
    scope = (
        "all eligible training series"
        if m["scope"] == "development"
        else "seed-42 training sample"
    )
    basis = (
        f"FreshRetailNet-50K training, {m['start']} through {m['cutoff']} inclusive. "
        f"{m['n']:,} store–product days from {m['series']:,} series across {m['days']} dates ({scope}). "
        "Sales below use globally normalized fulfilled quantities in [06:00,22:00), except the explicitly labeled 24-hour total. "
        "Row counts, valid selling hours and contributing entities are the denominators for daily, hourly and group measures respectively."
    )
    findings = insights(r)
    business = [
        "# Business insights",
        basis,
        "## Portfolio summary",
        findings[0][1] + " " + findings[3][1],
    ]
    for question, obs, interpretation, alternative, investigation, limit in findings:
        business.extend(
            [
                "## " + question,
                obs,
                f"**Possible interpretation.** {interpretation} **Alternative explanation.** {alternative}",
                f"**Investigation.** {investigation} **Confidence and limits.** {limit}",
            ]
        )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "business-insights.md").write_text(
        "\n\n".join(business) + "\n", encoding="utf-8"
    )
    lines = [
        "# Fulfilled sales and stock availability",
        basis,
        "## Executive summary",
        findings[0][1] + " " + findings[4][1],
        "[Ten business questions and their measured answers](business-insights.md)",
        "## Scope and source reconciliation",
        "The immutable Phase 3 training file has 4,500,000 rows, 19 fields and 90 dates (March 28–June 25). "
        "The first 42 dates are the longest allowed EDA prefix. Later validation and calibration dates are reserved. "
        "The final evaluation file is outside the input allowlist. The Phase 3 manifest supplies these full-training structural references only:",
        table(
            pd.DataFrame(
                m["references"].items(), columns=["90-day training reference", "Count"]
            )
        ),
        "The seven integer identifiers encode membership. Their means have no business interpretation. "
        "The date and ordered hourly arrays supply time. Binary holiday, activity and hourly stockout indicators describe context. "
        "Numerical measures include daily and hourly normalized sales, a stockout-hour count, the discount factor and four weather readings.",
        table(
            r["segments"]
            .groupby("level")
            .size()
            .rename("Distinct IDs in prefix")
            .reset_index()
        ),
        "## Distribution of observed quantities",
        "The mean allocates the total evenly across observations. The median splits ordered observations in half. "
        "The standard deviation (sample denominator n−1) measures spread around the mean. Percentiles locate ordered values, "
        "and the IQR spans the middle half. Positive moment skewness indicates a longer upper tail. "
        "The zero percentage measures how often a recorded value is exactly zero. An em dash indicates an undefined statistic.",
        table(r["statistics"].reset_index()),
        "Daily refers to all 24 hours. Sales and positive_sales refer to the 16-hour sum, the latter conditional on positive days. "
        "Weather statistics here count store–product days. Exact percentiles interpolate within cumulative value frequencies. "
        "Outside_fence counts values beyond Q1−1.5×IQR or Q3+1.5×IQR. These observations stay in the data.",
        "## Hours, dates and the week",
        findings[1][1] + " " + findings[2][1],
    ]
    h = r["hour"].groupby("hour").sum()
    hourly = h.assign(
        mean=h.sales / h["count"],
        flag_pct=100 * h.flag / h["count"],
        unflagged_sales=h.sales - h.flag_sales,
    )
    lines.extend(
        [
            table(
                hourly[
                    [
                        "count",
                        "sales",
                        "mean",
                        "flag",
                        "flag_pct",
                        "flag_sales",
                        "unflagged_sales",
                    ]
                ].reset_index()
            ),
            table(
                r["weekday"].assign(day=lambda t: np.array(DAY_NAMES)[t.weekday])[
                    ["day", "n", "sales", "mean", "flag_pct"]
                ]
            ),
            "The daily trace uses a trailing seven-date average for descriptive smoothing. It never uses a future day.",
            "## Store, item and merchandising groups",
            findings[6][1],
            "Rankings require at least one complete series’ worth of observed days. Each mean divides window sales by its own store–product day count. "
            "The full segment table includes 24-hour and window totals, variability, zero and flag rates, contributing store/product counts, "
            "and a separately labeled within-sample median with its own support. [Detailed group comparisons](eda-segments.csv)",
        ]
    )
    for title, key, low in [
        ("Top products", "product_id", False),
        ("Bottom products", "product_id", True),
        ("Top stores", "store_id", False),
    ]:
        lines.extend(
            [
                "### " + title,
                table(
                    ranked(r, key, low)[
                        [
                            "id",
                            "n",
                            "stores",
                            "products",
                            "sales",
                            "mean",
                            "zero_pct",
                            "flag_pct",
                        ]
                    ]
                ),
            ]
        )
    lines.extend(
        [
            "## Availability, exposure and possible censoring",
            findings[3][1] + " " + findings[5][1],
            findings[4][1],
            table(r["state"][["state", "n", "sales", "mean", "sd", "flag_pct"]]),
            "### Matched comparison in the 100-series sample",
            f"Start with {m['sample_n']:,} sampled store–product days over the same dates. Compare each flagged state to unflagged days "
            "within a store, product, weekday and activity stratum. Average state-specific sales per day, take their difference, "
            "then average strata within pairs and give each supported pair one vote. Counts identify overlap and lost support.",
            table(r["matched"]),
            "Each difference is flagged-state mean minus unflagged mean, in normalized window sales. "
            "Selection into stockouts depends on both customer purchases and supply decisions. This contrast cannot identify a lost-demand quantity.",
            "## Discounts, activity, weather and holidays",
            findings[7][1],
            table(r["discount"][["band", "n", "sales", "mean", "sd", "flag_pct"]]),
            "Factor 1 is the reference. Values above 1 remain as observed. Phase 3 reported 34 such observations across all 90 training dates.",
            table(r["activity"][["activity_flag", "n", "mean", "sd", "flag_pct"]]),
            table(r["holiday"][["holiday_flag", "n", "mean", "sd", "flag_pct"]]),
            "Holiday comparisons are sensitive to weekday and product mix. The tables below retain their support and category/activity composition.",
            table(
                r["holiday_weekday"][
                    ["weekday", "holiday_flag", "n", "mean", "sd", "flag_pct"]
                ]
            ),
            table(
                r["context_category"][
                    [
                        "first_category_id",
                        "holiday_flag",
                        "activity_flag",
                        "n",
                        "mean",
                        "sd",
                        "flag_pct",
                    ]
                ]
            ),
            findings[8][1]
            + " Weather fields keep their published scales. Each city-date averages recorded weather and summarizes "
            "fulfilled sales, their within-city-date standard deviation, and flagged hours across contributing rows. "
            "Category-specific rank associations use city-date outcomes for that category and the city-date weather mean.",
            table(r["weather_category"]),
            "## Correlations on city-dates",
            "Each city-date carries equal weight. Pearson measures linear association; Spearman ranks values and measures monotone association. "
            "A positive sign means values tend to rise together; a negative sign indicates opposite ordering. Weak coefficients can hide nonlinear "
            "relationships. Sales variability partly derives from the same observations as mean sales. City and calendar effects can confound associations. "
            "No significance or independence claim is made. Constant columns have undefined correlation.",
            "### Pearson",
            table(r["pearson"].rename_axis("variable").reset_index()),
            "### Spearman",
            table(r["spearman"].rename_axis("variable").reset_index()),
            "## Intermittent recorded sales in the development sample",
            findings[9][1],
            "ADI equals eligible dates divided by positive dates. Mean gap is elapsed calendar days between successive observed positive dates. "
            "CV² squares the sample standard deviation of positive amounts divided by their mean. A missing eligible date breaks a zero run. "
            "All-zero histories have undefined ADI and CV²; a single positive provides ADI only. "
            "Classifications require 14 eligible dates and two positives. ADI ≥1.32 denotes intermittent spacing and CV² ≥0.49 denotes erratic size. "
            "Both together yield lumpy, neither yields smooth. These historical heuristics depend on observation frequency and censoring. "
            "[Syntetos, Boylan & Croston (2005)](https://doi.org/10.1057/palgrave.jors.2601841)",
            table(
                r["profiles"]
                .groupby(["cohort", "profile"])
                .agg(
                    series=("days", "size"),
                    eligible_days=("days", "sum"),
                    median_zero_pct=("zero_pct", "median"),
                    median_gap=("mean_gap", "median"),
                    median_adi=("adi", "median"),
                    median_cv2=("cv2", "median"),
                    max_zero_run=("longest_zero", "max"),
                )
                .reset_index()
            ),
            "The five example series are the sample extrema by total window sales, total flagged hours or number of zero days. "
            "Tied series use ascending store and product IDs. Amber markers identify a day with at least one flag.",
        ]
    )
    if figures:
        lines.append("## Figures")
        for i, title in enumerate(FIGURES, 1):
            lines.append(
                f"![{title.replace('_', ' ').capitalize()}](figures/eda/{filename(i)})"
            )
    lines.extend(
        [
            "## Limitations and hypotheses",
            "Fulfilled sales are a lower bound under the simplified lost-sales assumptions. The data omit physical stock, expiry and true lost demand. "
            "The prefix covers only a few weekly cycles. Same-day weather and activity are retrospective context. "
            "Future preprocessing should preserve observed zero versus unknown and verify the price-factor exceptions. "
            "Later experiments can test whether matched historical hours improve recovery on synthetic masks and whether stocking exposure changes forecast bias. "
            "Only the ML evaluation phase can assess those hypotheses on chronological folds.",
            f"Deterministic table fingerprint: `{fingerprint(r)}`.",
        ]
    )
    (directory / "exploratory-data-analysis.md").write_text(
        "\n\n".join(lines) + "\n", encoding="utf-8"
    )
    r["segments"].assign(
        source="FreshRetailNet-50K training",
        scope=m["scope"],
        start=m["start"],
        cutoff=m["cutoff"],
        sample_basis="seed 42; sample_n rows",
    ).to_csv(directory / "eda-segments.csv", index=False, float_format="%.8g")

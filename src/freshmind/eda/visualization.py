"""Render accessible, headless PNG figures from the analysis tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .pipeline import DAY_NAMES

TEAL, GREEN, NAVY, AMBER, RED = "#087e83", "#187853", "#15354a", "#a65b08", "#a33b45"
FIGURES = [
    "sales_distribution",
    "hourly_sales_pattern",
    "weekday_sales",
    "daily_sales_trend",
    "sales_heatmap",
    "product_performance",
    "store_performance",
    "category_comparison",
    "stockout_distribution",
    "hourly_stockouts",
    "stockout_duration",
    "sales_vs_stockouts",
    "discount_analysis",
    "weather_relationships",
    "holiday_comparison",
    "correlation_heatmap",
    "sales_concentration",
    "intermittent_sales",
    "representative_series",
]


def filename(number):
    return f"{number:02}_{FIGURES[number - 1]}.png"


def ranked(r, level, low=False):
    t = r["segments"].query("level == @level")
    t = t[t.n >= r["meta"]["days"]]
    return t.sort_values(["sales", "id"], ascending=[low, True]).head(10)


def render(r, directory: Path):
    existing = set(plt.get_fignums())
    try:
        return _render(r, directory)
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


def _render(r, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    sns.set_theme(
        style="whitegrid",
        rc={
            "axes.labelcolor": NAVY,
            "text.color": NAVY,
            "axes.edgecolor": "#d1dcdf",
            "grid.color": "#e6edef",
            "font.size": 10,
            "figure.facecolor": "white",
        },
    )
    m = r["meta"]
    paths = []

    def setup(title, rows=1, cols=1, size=(9, 4.6)):
        fig, ax = plt.subplots(rows, cols, figsize=size, squeeze=False)
        fig.suptitle(
            title, x=0.075, ha="left", y=0.98, weight="bold", color=NAVY, fontsize=15
        )
        return fig, ax.ravel()

    def save(fig, detail, sample=False):
        n = m["sample_n"] if sample else m["n"]
        scope = (
            "100-series sample"
            if sample or m["scope"] == "sample"
            else "all development series"
        )
        foot = f"FreshRetailNet-50K training  |  {m['start']} to {m['cutoff']}  |  {scope}  |  {n:,} store–product days"
        fig.text(
            0.075, 0.018, foot + "\n" + detail, fontsize=8, color=NAVY, va="bottom"
        )
        fig.tight_layout(rect=(0.015, 0.117, 0.99, 0.925), pad=1)
        path = directory / filename(len(paths) + 1)
        try:
            fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
        finally:
            plt.close(fig)
        paths.append(path)

    def bars(ax, t, col, label):
        ax.barh(t.id.astype(str)[::-1], t[col].iloc[::-1], color=TEAL)
        ax.set_xlabel(label)
        ax.tick_params(labelsize=8)

    h = r["hour"].groupby("hour").sum()
    hour = h.index
    w = r["weekday"].sort_values("weekday")
    d = r["date"].sort_values("dt")
    hist = r["distribution"]
    stats = r["statistics"].loc["sales"]
    fig, axes = setup("How much sells in one selling window?", 2, 2, (10, 7))
    x = hist.value.to_numpy()
    weights = hist["count"].to_numpy()
    axes[0].hist(x, weights=weights, bins=50, color=TEAL)
    axes[0].set(
        xlabel="Fulfilled sales (normalized units)", ylabel="Store–product days"
    )
    axes[1].hist(np.log1p(x), weights=weights, bins=40, color=GREEN)
    axes[1].set(xlabel="log(1 + fulfilled sales)", ylabel="Store–product days")
    axes[2].step(x, np.cumsum(weights) / sum(weights), where="post", color=TEAL)
    axes[2].set(xlabel="Fulfilled sales", ylabel="Cumulative share", ylim=(0, 1.02))
    lo = x[x >= stats.p25 - 1.5 * stats.iqr].min()
    hi = x[x <= stats.p75 + 1.5 * stats.iqr].max()
    axes[3].bxp(
        [dict(med=stats["median"], q1=stats.p25, q3=stats.p75, whislo=lo, whishi=hi)],
        orientation="horizontal",
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#a9dace"},
    )
    axes[3].set(xlabel="Central spread in normalized units", yticks=[])
    save(
        fig,
        "One observation per day. Box whiskers stop at the last values within 1.5 IQR; tails appear in the histograms.",
    )
    fig, (ax,) = setup("Fulfilled sales through the selling day")
    ax.plot(hour, h.sales / h["count"], "o-", color=TEAL)
    ax.set(
        xticks=hour,
        xlabel="Local hour beginning",
        ylabel="Normalized sales per observed hour",
    )
    save(
        fig,
        "Each hourly mean divides total fulfilled sales by the number of observed store–product hours.",
    )
    fig, (ax,) = setup("Sales by day of week")
    ax.bar(
        np.array(DAY_NAMES)[w.weekday],
        w["mean"],
        color=[GREEN if i >= 5 else TEAL for i in w.weekday],
    )
    ax.set(ylabel="Normalized sales per store–product day", xlabel="Local weekday")
    save(
        fig,
        "Daily means use actual observed rows for each weekday. Green indicates Saturday and Sunday.",
    )
    fig, (ax,) = setup("Daily fulfilled sales and their trailing average")
    dates = np.array(d.dt, dtype="datetime64[D]")
    ax.plot(dates, d["mean"], label="Daily", color=TEAL)
    ax.plot(
        dates, d["mean"].rolling(7).mean(), label="Trailing 7 dates", color=AMBER, lw=2
    )
    ax.legend()
    ax.tick_params(axis="x", rotation=25)
    ax.set_ylabel("Normalized sales per store–product day")
    save(
        fig,
        "Trailing mean begins at the seventh observed date. Each date uses its own row count.",
    )

    def heat(field, title, label, percent=False):
        fig, (ax,) = setup(title)
        vals = r["hour"].assign(
            value=lambda x: (
                x[field] / x["count"].replace(0, np.nan) * (100 if percent else 1)
            )
        )
        grid = vals.pivot(index="weekday", columns="hour", values="value")
        sns.heatmap(
            grid, ax=ax, cmap="YlGnBu", yticklabels=DAY_NAMES, cbar_kws={"label": label}
        )
        ax.set(xlabel="Local hour beginning", ylabel="Weekday")
        ax.tick_params(axis="y", rotation=0)
        save(
            fig,
            "Each cell uses observed store–product hours for its weekday and local hour.",
        )

    heat(
        "sales",
        "When during the week do fulfilled sales peak?",
        "Mean normalized sales",
    )
    fig, axes = setup("Product volume at both ends of the ranking", 1, 2, (10, 5.3))
    for ax, low, title in zip(
        axes, [False, True], ["Highest volume", "Lowest volume"], strict=True
    ):
        bars(ax, ranked(r, "product_id", low), "sales", "Total normalized sales")
        ax.set_title(title)
    save(
        fig,
        f"Anonymized product IDs. Minimum support {m['days']} store–product days; ties ordered by ID.",
    )
    fig, (ax,) = setup("Stores with the largest recorded volume", size=(9, 5))
    bars(ax, ranked(r, "store_id"), "sales", "Total normalized selling-window sales")
    save(
        fig,
        "Store IDs ranked by total volume; assortments and exposure differ by store.",
    )
    fig, axes = setup("Category exposure and city sales intensity", 1, 2, (10, 5))
    cat = ranked(r, "first_category_id")
    bars(axes[0], cat, "flag_pct", "Flagged hours / observed hours (%)")
    axes[0].set_title("First-category IDs by volume")
    bars(axes[1], ranked(r, "city_id"), "mean", "Normalized sales per observed day")
    axes[1].set_title("City IDs by volume")
    save(fig, "Up to ten largest groups by volume. Denominators are within each group.")
    fig, (ax,) = setup("Number of flagged hours in a selling window")
    sev = r["severity"]
    ax.bar(
        sev.flagged_hours,
        100 * sev.n / m["n"],
        color=[
            GREEN if x == 0 else RED if x == 16 else AMBER for x in sev.flagged_hours
        ],
    )
    ax.set(
        xticks=range(17),
        xlabel="Flagged hours out of 16",
        ylabel="Share of store–product days (%)",
    )
    save(
        fig,
        "One observation per selling window, including days with zero flagged hours.",
    )
    heat(
        "flag",
        "Where stockout flags concentrate in the week",
        "Flagged hours (%)",
        True,
    )
    fig, (ax,) = setup("Duration of uninterrupted stockout flags")
    runs = r["runs"]
    ax.bar(runs.hours, runs.runs, color=AMBER)
    ax.set(
        xticks=range(1, 17),
        xlabel="Consecutive flagged hours",
        ylabel="Within-day episodes",
    )
    save(
        fig,
        f"Each of {int(runs.runs.sum()):,} runs ends at the first unflagged hour or at the close of the selling window.",
    )
    fig, axes = setup(
        "Fulfilled sales under different availability conditions", 1, 2, (11, 4.9)
    )
    axes[0].plot(sev.flagged_hours, sev["mean"], "o-", color=TEAL)
    axes[0].set(
        xlabel="Flagged hours per day", ylabel="Mean normalized daily window sales"
    )
    axes[1].plot(
        hour, h.flag_sales / h.flag.replace(0, np.nan), label="Flagged", color=AMBER
    )
    axes[1].plot(
        hour,
        (h.sales - h.flag_sales) / (h["count"] - h.flag).replace(0, np.nan),
        label="Unflagged",
        color=GREEN,
    )
    axes[1].set(xlabel="Local hour beginning", ylabel="Mean normalized hourly sales")
    axes[1].legend()
    save(
        fig,
        "Left: one day per observation. Right: each line divides by the hours in its own availability state.",
    )
    fig, axes = setup(
        "Discount factors, fulfilled sales and stockout exposure", 1, 2, (10, 5)
    )
    bands = (
        r["discount"]
        .set_index("band")
        .reindex(["below 0.8", "0.8 to <1", "1 (reference)", "above 1"])
        .dropna(subset=["n"])
    )
    for ax, col, label in zip(
        axes,
        ["mean", "flag_pct"],
        ["Mean normalized sales / day", "Flagged selling hours (%)"],
        strict=True,
    ):
        ax.barh(bands.index, bands[col], color=TEAL)
        ax.set_xlabel(label)
    save(
        fig,
        "Band counts (store–product days): "
        + ", ".join(f"{k}: {int(v):,}" for k, v in bands.n.items()),
    )
    fig, axes = setup("Weather and sales across city-dates", 2, 2, (10, 7))
    for ax, col in zip(
        axes,
        ["precpt", "avg_temperature", "avg_humidity", "avg_wind_level"],
        strict=True,
    ):
        ax.scatter(
            r["weather"][col], r["weather"].mean_sales, s=9, alpha=0.4, color=TEAL
        )
        ax.set(xlabel=col + " (published scale)", ylabel="Mean normalized sales")
    save(
        fig,
        f"One point per city-date ({len(r['weather']):,} points across {m['days']} dates); repeated weather is aggregated first.",
    )
    fig, axes = setup(
        "Holiday and activity groups differ in composition", 1, 2, (10, 4.8)
    )
    for ax, name, key in zip(
        axes, ["holiday", "activity"], ["holiday_flag", "activity_flag"], strict=True
    ):
        t = r[name]
        ax.bar(t[key].astype(str), t["mean"], color=[TEAL, AMBER][: len(t)])
        ax.set(xlabel=key + " (0 / 1)", ylabel="Mean normalized sales per day")
        for i, n in enumerate(t.n):
            ax.annotate(
                f"n={n:,}", (i, t["mean"].iloc[i]), ha="center", va="bottom", fontsize=8
            )
        ax.margins(y=0.17)
    save(
        fig,
        "Group means pool observed store–product days. Scheduling, weekday and category mix can influence these comparisons.",
    )
    fig, (ax,) = setup("Rank correlations across city-dates", size=(9, 6.2))
    labels = [
        "Rain",
        "Temp.",
        "Humidity",
        "Wind",
        "Mean sales",
        "Sales SD",
        "Flag rate",
    ]
    sns.heatmap(
        r["spearman"],
        vmin=-1,
        vmax=1,
        cmap="BrBG",
        annot=True,
        fmt=".2f",
        ax=ax,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Spearman correlation"},
    )
    ax.tick_params(axis="x", rotation=27)
    ax.tick_params(axis="y", rotation=0)
    save(
        fig,
        f"Equal weight per city-date (n={len(r['weather'])}); blank cells indicate undefined correlations.",
    )
    fig, (ax,) = setup("How concentrated are recorded product sales?")
    products = (
        r["segments"]
        .query("level == 'product_id'")
        .sort_values("sales", ascending=False)
    )
    ax.plot(
        np.r_[0, np.arange(1, len(products) + 1)] / len(products) * 100,
        np.r_[0, products.sales.cumsum() / products.sales.sum()] * 100,
        color=TEAL,
    )
    ax.plot([0, 100], [0, 100], ls=":", color=NAVY, label="Equal volume per product")
    ax.set(
        xlabel="Products ranked by volume (%)",
        ylabel="Cumulative recorded sales (%)",
        xlim=(0, 100),
        ylim=(0, 101),
    )
    ax.legend()
    save(
        fig,
        "Each product contributes its total normalized selling-window sales across observed store-days.",
    )
    fig, axes = setup("Intermittency depends on the availability filter", 1, 2, (10, 5))
    for ax, cohort in zip(axes, ["all", "stocked"], strict=True):
        t = r["profiles"].query("cohort == @cohort and profile != 'insufficient'")
        ax.scatter(t.adi, t.cv2, s=18, alpha=0.65, color=TEAL)
        ax.axvline(1.32, color=AMBER, ls=":")
        ax.axhline(0.49, color=AMBER, ls=":")
        ax.set(
            title=f"{cohort.capitalize()} days · {len(t)} eligible series",
            xlabel="Eligible days per positive day",
            ylabel="CV² of positive sales",
        )
    save(
        fig,
        "Each point is one series with ≥14 eligible days and ≥2 positive days. Dotted lines are exploratory cutoffs.",
        True,
    )
    fig, axes = setup(
        "Five reproducibly selected training-series histories", 5, 1, (10, 10)
    )
    for ax, (label, g) in zip(
        axes, r["examples"].groupby("example", sort=False), strict=True
    ):
        g = g.sort_values("dt")
        date = np.array(g.dt, dtype="datetime64[D]")
        ax.plot(date, g.sales, color=TEAL, lw=1.4)
        flag = g["flags"] > 0
        ax.scatter(date[flag], g.sales[flag], s=11, color=AMBER)
        ax.set_title(
            f"{label.capitalize()} · store {g.store_id.iloc[0]} / product {g.product_id.iloc[0]}",
            fontsize=10,
            loc="left",
        )
        ax.set_ylabel("Sales")
    save(
        fig,
        "Normalized window sales per day. Amber points indicate ≥1 flagged hour. Ties resolved by store/product ID.",
        True,
    )
    return paths

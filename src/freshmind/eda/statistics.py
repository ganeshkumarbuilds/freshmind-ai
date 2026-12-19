"""Count-weighted statistics and within-day availability measures."""

import numpy as np
import pandas as pd


def ratio(a, b):
    return a / b if b else np.nan


def frequencies(values):
    data = np.asarray(values, dtype=float)
    x, n = np.unique(data[np.isfinite(data)], return_counts=True)
    return dict(zip(x, n, strict=True))


def describe(freq):
    """Exact percentiles by linear interpolation between ordered observations."""
    x = np.array(sorted(freq), float)
    w = np.array([freq[k] for k in x], dtype=np.int64)
    n = int(w.sum())

    def quantile(p):
        if not n:
            return np.nan
        h = (n - 1) * p
        a, b = np.searchsorted(w.cumsum(), [int(h), int(np.ceil(h))], side="right")
        return x[a] + (h % 1) * (x[b] - x[a])

    mean = ratio(x @ w, n)
    centered = x - mean
    m2 = ratio((centered**2) @ w, n)
    q = {
        k: quantile(p)
        for k, p in zip(
            ("p05", "p25", "median", "p75", "p95", "p99"),
            (0.05, 0.25, 0.5, 0.75, 0.95, 0.99),
            strict=True,
        )
    }
    iqr = q["p75"] - q["p25"]
    out = (x < q["p25"] - 1.5 * iqr) | (x > q["p75"] + 1.5 * iqr)
    return dict(
        n=n,
        mean=mean,
        sd=np.sqrt(m2 * n / (n - 1)) if n > 1 else np.nan,
        min=x[0] if n else np.nan,
        max=x[-1] if n else np.nan,
        **q,
        iqr=iqr,
        skew=ratio((centered**3) @ w, n * m2**1.5) if m2 > 0 else np.nan,
        zero_pct=100 * ratio(freq.get(0.0, 0), n),
        outside_fence=int(w[out].sum()),
    )


def calendar(dates):
    wd = pd.DatetimeIndex(dates).dayofweek.to_numpy()
    return wd, wd >= 5


def hours(array):
    if array.ndim != 2 or array.shape[1] != 24:
        raise ValueError("Expected 24 aligned hourly slots")
    return array[:, 6:22]


def run_lengths(mask):
    edges = np.diff(np.pad(np.asarray(mask, dtype=np.int8), ((0, 0), (1, 1))), axis=1)
    return np.where(edges == -1)[1] - np.where(edges == 1)[1]


def severity(count):
    return np.select(
        [count == 0, count == 16], ["unflagged", "full"], default="partial"
    )


class Hourly:
    """Seven weekday by sixteen hour counters, each weighted by valid hours."""

    def __init__(self):
        for name in (
            "sales",
            "count",
            "flag",
            "flag_sales",
            "positive_flagged",
            "zero_unflagged",
        ):
            setattr(self, name, np.zeros((7, 16)))
        self.runs = np.zeros(17, dtype=np.int64)

    def update(self, sales, flags, wd):
        for day in np.unique(wd):
            y, f = sales[wd == day], flags[wd == day]
            self.sales[day] += y.sum(axis=0)
            self.count[day] += len(y)
            self.flag[day] += f.sum(axis=0)
            self.flag_sales[day] += (y * f).sum(axis=0)
            self.positive_flagged[day] += ((y > 0) & (f == 1)).sum(axis=0)
            self.zero_unflagged[day] += ((y == 0) & (f == 0)).sum(axis=0)
        self.runs += np.bincount(run_lengths(flags), minlength=17)


def grouped(frame, by):
    work = frame.assign(
        n=1,
        sq=frame.sales**2,
        zero=(frame.sales == 0).astype(int),
        any_flag=(frame["flags"] > 0).astype(int),
    )
    return work.groupby(by, observed=True)[
        ["n", "daily", "sales", "sq", "zero", "flags", "any_flag"]
    ].sum()


def summarize(t):
    n = t.n
    return t.assign(
        mean=t.sales / n,
        sd=np.sqrt(
            ((t.sq - t.sales**2 / n) / (n - 1).replace(0, np.nan)).clip(lower=0)
        ),
        zero_pct=100 * t.zero / n,
        flag_pct=100 * t["flags"] / (16 * n),
        any_pct=100 * t.any_flag / n,
    )


def correlations(frame, method):
    return frame.corr(method=method, min_periods=3)


def intermittency(sales, dates):
    y = np.asarray(sales, dtype=float)
    d = pd.DatetimeIndex(dates)
    positive = y[y > 0]
    n = len(positive)
    adi = ratio(len(y), n)
    cv2 = (positive.std(ddof=1) / positive.mean()) ** 2 if n >= 2 else np.nan
    longest = current = 0
    for i, value in enumerate(y):
        if i and (d[i] - d[i - 1]).days != 1:
            current = 0
        current = current + 1 if value == 0 else 0
        longest = max(longest, current)
    label = "insufficient"
    if len(y) >= 14 and n >= 2:
        label = (("smooth", "erratic"), ("intermittent", "lumpy"))[int(adi >= 1.32)][
            int(cv2 >= 0.49)
        ]
    return dict(
        days=len(y),
        positives=n,
        zero_pct=100 * ratio(len(y) - n, len(y)),
        adi=adi,
        cv2=cv2,
        mean_gap=np.diff(d[y > 0].to_numpy(dtype="datetime64[D]")).astype(int).mean()
        if n >= 2
        else np.nan,
        longest_zero=longest,
        profile=label,
    )

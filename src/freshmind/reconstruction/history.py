"""Bounded historical reconstruction with observed-sales lower bounds."""

from dataclasses import dataclass

import numpy as np

METHODS = ("median", "hierarchical", "contextual")


@dataclass(frozen=True)
class Reconstruction:
    lower: np.ndarray
    central: np.ndarray
    upper: np.ndarray
    support: np.ndarray
    fallback: np.ndarray
    dispersion: np.ndarray


def _quantiles(values):
    count = np.isfinite(values).sum(axis=0)
    ordered = np.sort(values, axis=0)
    result = []
    for q in (0.25, 0.5, 0.75):
        pos = np.maximum(count - 1, 0) * q
        low = np.floor(pos).astype(int)
        high = np.ceil(pos).astype(int)
        a = np.take_along_axis(ordered, low[None], axis=0)[0]
        b = np.take_along_axis(ordered, high[None], axis=0)[0]
        result.append(a + (b - a) * (pos - low))
    return count, *result


class HourlyHistory:
    def __init__(self, products, lookback=28, minimum=3, batch_size=4096):
        if lookback < 1 or minimum < 1 or batch_size < 1:
            raise ValueError("Invalid historical support configuration")
        self.products = np.unique(products, return_inverse=True)[1]
        self.lookback = lookback
        self.minimum = minimum
        self.batch_size = batch_size
        self.days = []
        self.origin = None

    def _validate(self, when, sales, flags, count):
        if self.origin is not None and when <= self.origin:
            raise ValueError("Historical days must advance chronologically")
        if (
            sales.shape != (count, 16)
            or flags.shape != sales.shape
            or not np.isfinite(sales).all()
            or (sales < 0).any()
            or not np.isin(flags, [0, 1]).all()
        ):
            raise ValueError("Invalid selling-hour observations")

    def observe(self, when, sales, flags):
        self._validate(when, sales, flags, len(self.products))
        values = np.where(flags, np.nan, sales).astype(np.float32)
        self.days = [(d, v) for d, v in self.days if (when - d).days < self.lookback]
        self.days.append((when, values))
        self.origin = when

    def _profiles(self, history):
        total = np.zeros((len(self.products), 16))
        count = np.zeros(total.shape, dtype=np.int32)
        square = np.zeros(total.shape)
        for _, values in history:
            valid = np.isfinite(values)
            clean = np.where(valid, values, 0).astype(float)
            total += clean
            square += clean**2
            count += valid
        n = int(self.products.max()) + 1
        pooled = np.stack(
            [
                np.bincount(self.products, weights=total[:, h], minlength=n)
                for h in range(16)
            ],
            axis=1,
        )
        support = np.stack(
            [
                np.bincount(self.products, weights=count[:, h], minlength=n)
                for h in range(16)
            ],
            axis=1,
        )
        product = np.divide(
            pooled, support, out=np.zeros_like(pooled), where=support > 0
        )
        broader = np.divide(
            total.sum(0), count.sum(0), out=np.zeros(16), where=count.sum(0) > 0
        )
        return total, count, square, product, support, broader

    def reconstruct(self, when, sales, flags, method, indices=None):
        indices = (
            np.arange(len(self.products)) if indices is None else np.asarray(indices)
        )
        self._validate(when, sales, flags, len(indices))
        if method not in METHODS:
            raise ValueError("Unknown reconstruction method")
        lower = sales.copy()
        central = sales.copy()
        upper = sales.copy()
        support = np.zeros(sales.shape, dtype=np.int16)
        fallback = np.where(flags, 4, 0).astype(np.uint8)
        dispersion = np.zeros(sales.shape, dtype=np.float32)
        history = [(d, v) for d, v in self.days if (when - d).days <= self.lookback]
        if not history or not np.any(flags):
            return Reconstruction(lower, central, upper, support, fallback, dispersion)
        profiles = self._profiles(history) if method != "median" else None
        for start in range(0, len(indices), self.batch_size):
            stop = min(start + self.batch_size, len(indices))
            ix = indices[start:stop]
            if not np.any(flags[start:stop]):
                continue
            values = np.stack([v[ix] for _, v in history])
            count, lo, mid, hi = _quantiles(values)
            level = np.where(count >= self.minimum, 1, 4).astype(np.uint8)
            if method == "contextual":
                contextual = [
                    v[ix] for d, v in history if d.weekday() == when.weekday()
                ]
                if contextual:
                    cn, cl, cm, ch = _quantiles(np.stack(contextual))
                    use = cn >= 2
                    count = np.where(use, cn, count)
                    lo = np.where(use, cl, lo)
                    mid = np.where(use, cm, mid)
                    hi = np.where(use, ch, hi)
                    level = np.where(use, 5, level)
            if profiles is not None:
                totals, counts, squares, product, pooled_count, broader = profiles
                n = counts[ix].sum(1)
                avg = np.divide(
                    totals[ix].sum(1), n, out=np.zeros(len(ix)), where=n > 0
                )
                variance = (
                    np.divide(squares[ix].sum(1), n, out=np.zeros(len(ix)), where=n > 0)
                    - avg**2
                )
                sd = np.sqrt(np.maximum(variance, 0))
                shape = product[self.products[ix]]
                known = pooled_count[self.products[ix]] >= self.minimum
                shape = np.where(known, shape, broader)
                shape_mean = shape.mean(1)
                normalized = np.divide(
                    shape,
                    shape_mean[:, None],
                    out=np.ones_like(shape),
                    where=shape_mean[:, None] > 0,
                )
                candidate = avg[:, None] * normalized
                use = (level == 4) & (n[:, None] >= self.minimum)
                mid = np.where(use, candidate, mid)
                lo = np.where(use, np.maximum(0, candidate - sd[:, None]), lo)
                hi = np.where(use, candidate + sd[:, None], hi)
                level = np.where(use, np.where(known, 2, 3), level)
                count = np.where(use, n[:, None], count)
            obs = sales[start:stop]
            active = flags[start:stop].astype(bool) & (level != 4)
            central[start:stop] = np.where(active, np.maximum(obs, mid), obs)
            lower[start:stop] = np.where(active, np.maximum(obs, lo), obs)
            upper[start:stop] = np.where(
                active, np.maximum(central[start:stop], hi), obs
            )
            support[start:stop] = np.where(flags[start:stop], count, 0)
            fallback[start:stop] = np.where(flags[start:stop], level, 0)
            dispersion[start:stop] = np.where(active, np.maximum(hi - lo, 0), 0)
        return Reconstruction(lower, central, upper, support, fallback, dispersion)


def synthetic_mask(sales, flags, seed):
    """Deterministic isolated, consecutive and partial masks on unflagged hours."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, 16, size=len(sales))
    severity = rng.choice([0.0, 0.25, 0.5], size=len(sales))
    lengths = rng.choice([1, 3], size=len(sales))
    hours = np.arange(16)
    extra = (
        (hours >= starts[:, None])
        & (hours < starts[:, None] + lengths[:, None])
        & ~flags.astype(bool)
    )
    return np.where(extra, sales * severity[:, None], sales), extra

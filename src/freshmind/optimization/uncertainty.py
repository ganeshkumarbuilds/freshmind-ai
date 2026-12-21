"""Empirical residual quantiles and pooled finite-rank conformal radii."""

import math

import numpy as np


def empirical_quantile(values, probability):
    x = np.sort(np.asarray(values, dtype=float))
    if (
        x.ndim != 1
        or not len(x)
        or not np.isfinite(x).all()
        or not 0 <= probability <= 1
    ):
        raise ValueError("Invalid empirical quantile")
    return float(x[max(0, math.ceil(len(x) * probability) - 1)])


def conformal_radius(residuals, coverage):
    x = np.sort(np.abs(np.asarray(residuals, dtype=float)))
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or not 0 < coverage < 1:
        raise ValueError("Invalid conformal residuals")
    rank = math.ceil((len(x) + 1) * coverage)
    if rank > len(x):
        raise ValueError("Insufficient conformal support")
    return float(x[rank - 1])


def cohort_codes(volume, exposure):
    return np.searchsorted([0.5, 2.0], volume) * 3 + np.searchsorted(
        [0.1, 0.5], exposure
    )


def calibrate(
    residuals, cohorts, minimum=100, levels=(0.8, 0.9, 0.95), scenario_count=101
):
    residuals = np.asarray(residuals, dtype=float)
    cohorts = np.asarray(cohorts)
    if (
        residuals.shape != cohorts.shape
        or len(residuals) < minimum
        or not np.isfinite(residuals).all()
    ):
        raise ValueError("Insufficient finite residual support")
    result = {}
    for code in range(9):
        selected = residuals[cohorts == code]
        level = "cohort"
        if len(selected) < minimum:
            selected = residuals[cohorts // 3 == code // 3]
            level = "volume"
        if len(selected) < minimum:
            selected = residuals
            level = "population"
        ordered = np.sort(selected)
        probs = (np.arange(scenario_count) + 0.5) / scenario_count
        scenarios = ordered[np.ceil(probs * len(ordered)).astype(int) - 1]
        result[str(code)] = dict(
            support=len(ordered),
            fallback=level,
            scenarios=scenarios.tolist(),
            radii={str(c): conformal_radius(ordered, c) for c in levels},
            quantiles={
                str(q): empirical_quantile(ordered, q)
                for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
            },
        )
    return result


def intervals(point, record, coverage):
    radius = record["radii"][str(coverage)]
    point = np.asarray(point, dtype=float)
    if not np.isfinite(point).all() or (point < 0).any():
        raise ValueError("Invalid point forecast")
    return np.maximum(point - radius, 0), point + radius

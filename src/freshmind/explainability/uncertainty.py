"""Explanation of persisted uncertainty with independent historical diagnostics."""

import numpy as np

from freshmind.optimization.uncertainty import intervals


def explain_uncertainty(row, table, coverage, diagnostics=None):
    lower, upper = intervals(float(row.prediction), table, coverage)
    suffix = str(round(coverage * 100))
    np.testing.assert_allclose(
        [lower, upper],
        [row[f"lower_{suffix}"], row[f"upper_{suffix}"]],
        rtol=1e-12,
        atol=1e-12,
    )
    if row["support"] != table["support"] or row["fallback"] != table["fallback"]:
        raise ValueError("Calibration support mismatch")
    return dict(
        point=float(row.prediction),
        lower=float(lower),
        upper=float(upper),
        nominal_coverage=coverage,
        interval_width=float(upper - lower),
        residual_radius=table["radii"][str(coverage)],
        support=table["support"],
        cohort=int(row.cohort),
        fallback=table["fallback"],
        calibration_start="2024-05-30",
        calibration_end="2024-06-05",
        model_version=row.model_version,
        calibration_version=row.calibration_version,
        view="observed-sales" if row.model == "A" else "fully unflagged demand proxy",
        method="symmetric finite-rank absolute residual",
        independent_development_coverage=diagnostics,
        limitations="Nominal coverage describes a pooled interval target with temporal dependence; hidden demand remains unobserved.",
    )

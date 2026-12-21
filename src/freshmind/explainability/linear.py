"""Exact transformed-feature decomposition of the bounded linear model."""

import numpy as np

from freshmind.features.registry import registry


def contributions(model, frame, names):
    if tuple(frame.columns) != tuple(names) or len(names) != model.n_features_in_:
        raise ValueError("Feature schema mismatch")
    raw = frame.to_numpy(dtype=np.float32, na_value=np.nan)
    transformed = model.transform(raw).astype(np.float64)
    coef = np.asarray(model.coef_, dtype=np.float64)
    effect = transformed * coef
    reference = float(model.intercept_)
    direct = model.predict(raw)
    reconstructed = reference + effect.sum(axis=1)
    clipping = np.maximum(direct, 0) - direct
    return dict(
        raw=raw,
        missing=np.isnan(raw),
        transformed=transformed,
        reference=reference,
        reference_raw=model.scaler_mean_,
        coefficients=coef,
        contributions=effect,
        raw_prediction=direct,
        clipping=clipping,
        prediction=np.maximum(direct, 0),
        residual=reconstructed - direct,
    )


def feature_group(name):
    if "missing" in name or "count" in name:
        return "missing_history"
    if name == "sales_lag_1":
        return "recent_sales"
    if name == "sales_lag_7":
        return "weekly_seasonality"
    if name == "sales_lag_14":
        return "longer_history"
    if name.startswith("sales_"):
        return "rolling_statistics"
    return "calendar"


def feature_metadata(names):
    definitions = registry()
    return [
        dict(
            feature=name,
            label=name.replace("_", " ").title(),
            family=feature_group(name),
            units=definitions[name]["units"],
            interpretation=definitions[name]["calculation"],
        )
        for name in names
    ]

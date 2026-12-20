"""Frozen Phase 8 feature contracts and fold-local estimator construction."""

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline

from freshmind.features.registry import registry
from freshmind.forecasting.memory_efficient_preprocessing import (
    ExactMedianImputer,
    make_bounded_linear_model,
)

MODEL_NAMES = (
    "linear_regression",
    "ridge",
    "random_forest",
    "hist_gradient_boosting",
)


def feature_sets(config):
    """Return registered predictors only, in their frozen Phase 6 order."""
    definitions = registry()
    expected_a = tuple(
        name for name, row in definitions.items() if row["family"] == "A"
    )
    expected_b = tuple(definitions)
    if (
        tuple(config["feature_set_a"]) != expected_a
        or tuple(config["feature_set_b"]) != expected_b
        or len(expected_a) != 18
        or len(expected_b) != 57
    ):
        raise ValueError("Phase 8 feature allowlist differs from the Phase 6 registry")
    return {"A": expected_a, "B": expected_b}


def candidate_parameters(model_name, config):
    """Bounded, deterministic candidate order for sample-only inner tuning."""
    models = config["models"]
    if model_name == "linear_regression":
        return [
            {
                "fit_intercept": models[model_name]["fit_intercept"],
                "positive": models[model_name]["positive"],
            }
        ]
    if model_name == "ridge":
        return [{"alpha": float(alpha)} for alpha in models[model_name]["alphas"]]
    if model_name == "random_forest":
        fixed = {
            key: value
            for key, value in models[model_name].items()
            if key != "max_depth_candidates"
        }
        return [
            {
                **fixed,
                "max_depth": int(max_depth),
                "random_state": config["seed"],
            }
            for max_depth in models[model_name]["max_depth_candidates"]
        ]
    if model_name == "hist_gradient_boosting":
        fixed = {
            key: value
            for key, value in models[model_name].items()
            if key != "n_iter_leaf_candidates"
        }
        return [
            {
                **fixed,
                "max_iter": int(iterations),
                "max_leaf_nodes": int(leaves),
                "random_state": config["seed"],
            }
            for iterations, leaves in models[model_name]["n_iter_leaf_candidates"]
        ]
    raise ValueError(f"Unsupported Phase 8 model: {model_name}")


def make_estimator(model_name, parameters):
    """Construct preprocessing and estimator together for fold-local fitting."""
    if model_name in ("linear_regression", "ridge"):
        return make_bounded_linear_model(model_name, parameters)
    if model_name == "random_forest":
        return Pipeline(
            [
                (
                    "imputer",
                    ExactMedianImputer(keep_empty_features=True),
                ),
                ("model", RandomForestRegressor(**parameters)),
            ]
        )
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(**parameters)
    raise ValueError(f"Unsupported Phase 8 model: {model_name}")

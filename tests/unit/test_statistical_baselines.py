import numpy as np
import pandas as pd
import pytest

from freshmind.evaluation.benchmark import components, metrics, summarize
from freshmind.features.history import CATEGORY, CONTEXT, KEY, SALE, STOCK, History
from freshmind.forecasting import baselines
from freshmind.forecasting.baselines import forecast


def test_frozen_schedule_rejects_context_features(monkeypatch):
    features = {name: {"family": "context"} for name, _ in baselines.MODELS.values()}
    monkeypatch.setattr(baselines, "registry", lambda: features)

    with pytest.raises(ValueError, match="raw-history"):
        baselines.frozen_schedule()


def test_hand_metrics():
    m = summarize([0, 2, 4], [1, 1, 6])
    assert m["mae"] == pytest.approx(4 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(2))
    assert m["wape"] == pytest.approx(400 / 6)
    assert m["mape"] == 50 and m["bias"] == pytest.approx(2 / 3)
    assert np.isnan(summarize([0], [2])["wape"])
    assert np.isnan(summarize([], [])["mae"])
    with pytest.raises(ValueError):
        summarize([np.inf], [1])


def test_exact_zero_and_fallback():
    index = pd.MultiIndex.from_tuples([(1, 1), (2, 2), (3, 3)], names=KEY)
    x = pd.DataFrame(
        {
            "sales_lag_1": [0, np.nan, np.nan],
            "sales_lag_7": [2, np.nan, np.nan],
            "sales_mean_7": [1, 4, np.nan],
            "sales_count_7": [2, 1, 0],
        },
        index=index,
    )
    latest = pd.Series([0, 4, np.nan], index=index)
    result = forecast(x, "seasonal_naive", latest)
    np.testing.assert_allclose(result.prediction, [2, 4, np.nan], equal_nan=True)
    assert result.effective_method.tolist() == [
        "seasonal_naive",
        "latest",
        "unavailable",
    ]
    x["sales_lag_7"] = np.nan
    assert forecast(x, "seasonal_naive", latest).prediction.iloc[0] == 0
    assert not forecast(x, "ma7", latest).full_support.any()


def test_all_baselines_preserve_zero_and_report_fallback_source():
    index = pd.MultiIndex.from_tuples([(1, 10), (2, 20), (3, 30), (4, 40)], names=KEY)
    features = pd.DataFrame(
        {
            "sales_lag_1": [0.0, np.nan, np.nan, 0.0],
            "sales_lag_7": [2.0, np.nan, np.nan, np.nan],
            "sales_mean_7": [0.0, np.nan, np.nan, np.nan],
            "sales_count_7": [7, 0, 0, 0],
            "sales_mean_28": [3.0, np.nan, np.nan, np.nan],
            "sales_count_28": [28, 0, 0, 0],
        },
        index=index,
    )
    latest = pd.Series([5.0, 4.0, np.nan, 9.0], index=index)

    persistence = forecast(features, "persistence", latest)
    seasonal = forecast(features, "seasonal_naive", latest)
    ma7 = forecast(features, "ma7", latest)
    ma28 = forecast(features, "ma28", latest)

    assert persistence.prediction.iloc[0] == 0
    assert seasonal.prediction.iloc[0] == 2
    assert ma7.prediction.iloc[0] == 0
    assert ma28.prediction.iloc[0] == 3
    assert persistence.effective_method.tolist() == [
        "persistence",
        "latest",
        "unavailable",
        "persistence",
    ]
    assert seasonal.effective_method.tolist() == [
        "seasonal_naive",
        "latest",
        "unavailable",
        "persistence",
    ]
    assert ma7.fallback_reason.tolist() == [
        "none",
        "latest_eligible",
        "no_history",
        "exact_previous_day",
    ]
    assert seasonal.fallback_reason.iloc[3] == "exact_previous_day"
    assert ma28.support.tolist() == [28, 0, 0, 0]
    assert ma28.full_support.tolist() == [True, False, False, False]


def test_history_features_use_calendar_dates_and_available_zero_sales():
    history = History()
    for when, value in [
        (pd.Timestamp("2024-05-03").date(), 0.0),
        (pd.Timestamp("2024-05-08").date(), 4.0),
    ]:
        row = pd.DataFrame(
            [{CATEGORY: 1, SALE: value, STOCK: 0, **dict.fromkeys(CONTEXT, np.nan)}],
            index=pd.MultiIndex.from_tuples([(1, 2)], names=KEY),
        )
        history.observe(when, row)

    features = history.predict(pd.Timestamp("2024-05-09").date())

    assert np.isnan(features.loc[(1, 2), "sales_lag_7"])
    assert features.loc[(1, 2), "sales_mean_7"] == 2
    assert features.loc[(1, 2), "sales_count_7"] == 2
    assert features.loc[(1, 2), "sales_lag_1"] == 4


def test_metrics_account_for_missing_labels_and_undefined_denominators():
    result = summarize([0.0, 2.0, np.nan], [1.0, 1.0, 100.0])
    assert result["matched"] == 2
    assert result["missing_labels"] == 1
    assert result["actual"] == 2
    assert result["predicted"] == 2
    assert result["coverage_pct"] == 100
    assert result["wape"] == 100
    assert result["mape"] == 50

    all_zero = summarize([0.0, 0.0], [1.0, 2.0])
    assert np.isnan(all_zero["wape"])
    assert np.isnan(all_zero["mape"])
    assert "zero actual volume" in all_zero["undefined_reason"]

    empty = summarize([], [])
    assert np.isnan(empty["mae"])
    assert "no matched observations" in empty["undefined_reason"]


def test_pooled_metrics_use_sufficient_statistics_not_mean_percentages():
    first = components([1.0], [2.0]).sum()
    second = components([100.0], [90.0]).sum()
    pooled = metrics((first + second).to_frame().T).iloc[0]
    direct = summarize([1.0, 100.0], [2.0, 90.0])

    assert pooled["wape"] == pytest.approx(direct["wape"])
    assert pooled["wape"] != pytest.approx(
        np.mean([summarize([1.0], [2.0])["wape"], summarize([100.0], [90.0])["wape"]])
    )


def test_metrics_reject_negative_observations_and_predictions():
    with pytest.raises(ValueError, match="nonnegative"):
        summarize([-1.0], [1.0])
    with pytest.raises(ValueError, match="nonnegative"):
        summarize([1.0], [-1.0])


def test_forecast_rejects_invalid_keys_support_and_sales():
    index = pd.MultiIndex.from_tuples([(1, 2)], names=KEY)
    latest = pd.Series([2.0], index=index)
    features = pd.DataFrame(
        {
            "sales_lag_1": [2.0],
            "sales_mean_7": [2.0],
            "sales_count_7": [7],
        },
        index=index,
    )

    with pytest.raises(ValueError, match="keys"):
        forecast(features, "unknown", latest)
    with pytest.raises(ValueError, match="keys"):
        forecast(
            pd.concat([features, features]),
            "ma7",
            pd.concat([latest, latest]),
        )
    with pytest.raises(ValueError, match="keys"):
        forecast(
            features,
            "ma7",
            pd.Series([2.0], index=pd.MultiIndex.from_tuples([(2, 3)], names=KEY)),
        )

    invalid_support = [
        (np.nan, np.nan, np.nan),
        (np.nan, -1, 0),
        (np.nan, 8, 0),
        (np.nan, 1.5, 0),
        (1.0, 0, 1.0),
    ]
    for primary, count, previous in invalid_support:
        invalid = features.copy()
        invalid["sales_mean_7"] = primary
        invalid["sales_count_7"] = count
        invalid["sales_lag_1"] = previous
        with pytest.raises(ValueError, match="support"):
            forecast(invalid, "ma7", latest)

    negative = features.assign(sales_lag_1=-1.0)
    with pytest.raises(ValueError, match="forecast"):
        forecast(negative, "persistence", latest)

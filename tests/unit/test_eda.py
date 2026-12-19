import numpy as np
import pandas as pd
import pytest


def test_frequency_statistics_and_missing():
    from freshmind.eda.statistics import describe, frequencies, ratio

    counts = frequencies([0, 1, 2, 9, np.nan])
    stats = describe(counts)
    assert stats["n"] == 4 and stats["mean"] == 3 and stats["median"] == 1.5
    assert stats["sd"] == pytest.approx(np.std([0, 1, 2, 9], ddof=1))
    assert stats["p95"] == pytest.approx(np.percentile([0, 1, 2, 9], 95))
    assert stats["zero_pct"] == 25
    assert np.isnan(ratio(1, 0)) and np.isnan(describe({})["mean"])


def test_window_calendar_and_runs():
    from freshmind.eda.statistics import calendar, hours, run_lengths, severity

    a = np.zeros((2, 24))
    a[0, 20:22] = 1
    a[1, 6:9] = 1
    window = hours(a)
    assert window.shape == (2, 16) and window.sum() == 5
    assert run_lengths(window).tolist() == [2, 3]
    assert severity(np.array([0, 3, 16])).tolist() == ["unflagged", "partial", "full"]
    weekday, weekend = calendar(["2024-03-29", "2024-03-30"])
    assert weekday.tolist() == [4, 5] and weekend.tolist() == [False, True]
    with pytest.raises(ValueError):
        hours(np.zeros((1, 23)))


def test_weighted_segment_and_hour_aggregation():
    from freshmind.eda.statistics import Hourly, grouped, summarize

    f = pd.DataFrame(
        dict(
            category=[1, 1, 1],
            store_id=[1, 1, 2],
            product_id=[2, 2, 2],
            daily=[3.0, 0.0, 9.0],
            sales=[3.0, 0.0, 9.0],
            flags=[0, 1, 16],
        )
    )
    partials = [grouped(piece, ["category"]) for piece in [f.iloc[:1], f.iloc[1:]]]
    combined = summarize(pd.concat(partials).groupby(level=0).sum()).iloc[0]
    assert combined["mean"] == 4 and combined["zero_pct"] == pytest.approx(100 / 3)
    assert combined["flag_pct"] == pytest.approx(100 * 17 / 48)
    assert grouped(f, ["store_id", "product_id"]).shape[0] == 2
    h = Hourly()
    sales = np.array([[2.0] * 16, [0.0] * 16])
    stock = np.array([[1] * 16, [0] * 16])
    h.update(sales[:1], stock[:1], np.array([0]))
    h.update(sales[1:], stock[1:], np.array([0]))
    assert h.sales[0, 0] == 2 and h.count[0, 0] == 2 and h.positive_flagged.sum() == 16
    assert h.zero_unflagged.sum() == 16


def test_constant_correlation_and_sparse_series():
    from freshmind.eda.statistics import correlations, intermittency

    r = correlations(pd.DataFrame({"a": [1, 1, 1], "b": [1, 2, 3]}), "spearman")
    assert np.isnan(r.loc["a", "b"])
    dates = pd.date_range("2024-03-28", periods=4)
    zeros = intermittency([0.0, 0.0, 0.0, 0.0], dates)
    assert np.isnan(zeros["adi"]) and zeros["longest_zero"] == 4
    sparse = intermittency([1.0, 0.0, 0.0, 0.0], dates)
    assert sparse["adi"] == 4 and np.isnan(sparse["cv2"])
    assert intermittency([0.0, 0.0], [dates[0], dates[3]])["longest_zero"] == 1


def test_train_only_path_and_membership(tmp_path):
    from freshmind.eda.loading import approved, validate_members

    train = tmp_path / "train.parquet"
    allowed = (train,)
    with pytest.raises(ValueError):
        approved(tmp_path / "eval.parquet", allowed)
    assert approved(train, allowed) == train.resolve()
    keys = pd.DataFrame(
        dict(store_id=[1, 1], product_id=[2, 2], dt=["2024-03-28", "2024-03-29"])
    )
    validate_members(keys, [[1, 2]], "2024-03-28", "2024-03-29")
    with pytest.raises(ValueError):
        validate_members(keys, [[1, 3]], "2024-03-28", "2024-03-29")
    with pytest.raises(ValueError):
        validate_members(keys.iloc[[0, 0]], [[1, 2]], "2024-03-28", "2024-03-29")

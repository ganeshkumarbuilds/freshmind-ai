import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from freshmind.data.acquisition import sha256
from freshmind.features.history import KEY, SALE
from freshmind.features.pipeline import read_source
from freshmind.forecasting.baselines import MODELS


@pytest.mark.real_data
@pytest.mark.parametrize("scope", ["sample", "development"])
def test_benchmark_reconciliation(scope):
    root = Path(__file__).resolve().parents[2]
    out = max(
        (root / "data/processed/baselines-v1").glob(f"{scope}-*"),
        key=lambda p: p.stat().st_mtime,
    )
    manifest = json.loads((out / "manifest.json").read_bytes())
    for name, expected in manifest["physical"].items():
        assert sha256(out / name) == expected
    initial, dates, _, _ = read_source(root, scope)
    with initial:
        seed = initial.read(columns=[*KEY, SALE]).to_pandas().assign(target_date=dates)
    actual = pd.read_parquet(out / "scoring.parquet")
    hist = pd.concat([seed, actual[[*KEY, SALE, "target_date"]]]).pivot(
        index=KEY, columns="target_date", values=SALE
    )
    members = pd.read_parquet(out / "membership.parquet")
    assert len(members) == (100 if scope == "sample" else 50000)
    targets = pd.read_parquet(out / "targets.parquet")
    assert (
        len(targets) == len(members) * 21
        and not targets.duplicated([*KEY, "target_date"]).any()
    )
    expected_sums = {m: np.zeros(7) for m in MODELS}
    common_sums = {m: np.zeros(7) for m in MODELS}
    common_counts = 0
    with pq.ParquetFile(out / "predictions.parquet") as file:
        assert file.num_row_groups == 84
        for day_start in range(0, 84, 4):
            forecasts = {}
            target = None
            for offset in range(4):
                p = file.read_row_group(day_start + offset).to_pandas().set_index(KEY)
                d = p.target_date.iloc[0]
                model = p.model.iloc[0]
                assert target is None or d == target
                target = d
                assert p.index.equals(hist.index)
                assert p.index.is_unique
                assert p.target_date.eq(d).all()
                assert p.forecast_origin_date.eq(d - pd.Timedelta(days=1)).all()
                assert p.history_cutoff.eq(d - pd.Timedelta(days=1)).all()
                assert p.history_cutoff.max() < d <= pd.Timestamp("2024-05-29")

                if model == "persistence":
                    columns = [d - pd.Timedelta(days=1)]
                elif model == "seasonal_naive":
                    columns = [d - pd.Timedelta(days=7)]
                else:
                    width = int(model[2:])
                    columns = pd.date_range(
                        end=d - pd.Timedelta(days=1), periods=width, freq="D"
                    )
                expected = hist.reindex(columns=columns)
                primary = (
                    expected.iloc[:, 0]
                    if model in ("persistence", "seasonal_naive")
                    else expected.mean(axis=1)
                )
                past = hist.reindex(columns=hist.columns[hist.columns < d])
                latest = past.ffill(axis=1).iloc[:, -1]
                previous = hist.reindex(columns=[d - pd.Timedelta(days=1)]).iloc[:, 0]
                if model != "persistence":
                    primary = primary.fillna(previous)
                expected_prediction = primary.fillna(latest)
                np.testing.assert_allclose(
                    expected_prediction.to_numpy(),
                    p.prediction.to_numpy(),
                    atol=1e-12,
                    equal_nan=True,
                )
                assert (p.prediction.dropna() >= 0).all()
                forecasts[model] = p.prediction.to_numpy()

            y = hist.reindex(columns=[target]).iloc[:, 0].to_numpy()
            common = np.isfinite(y) & np.logical_and.reduce(
                [np.isfinite(value) for value in forecasts.values()]
            )
            common_counts += int(common.sum())
            for model, prediction in forecasts.items():
                valid = np.isfinite(y) & np.isfinite(prediction)
                error = prediction[valid] - y[valid]
                nonzero = y[valid] != 0
                sums = expected_sums[model]
                sums += [
                    np.abs(error).sum(),
                    np.square(error).sum(),
                    error.sum(),
                    np.abs(y[valid]).sum(),
                    np.abs(error[nonzero] / y[valid][nonzero]).sum(),
                    int(nonzero.sum()),
                    int(valid.sum()),
                ]
                error = prediction[common] - y[common]
                nonzero = y[common] != 0
                sums = common_sums[model]
                sums += [
                    np.abs(error).sum(),
                    np.square(error).sum(),
                    error.sum(),
                    np.abs(y[common]).sum(),
                    np.abs(error[nonzero] / y[common][nonzero]).sum(),
                    int(nonzero.sum()),
                    int(common.sum()),
                ]
    report = (
        pd.read_csv(out / "metrics.csv").query("family=='common'").set_index("model")
    )
    assert common_counts == int(report.loc[MODELS.keys(), "matched"].iloc[0])
    assert manifest["output_rows"]["targets"] == len(members) * 21
    assert manifest["output_rows"]["predictions"] == len(members) * 21 * 4
    for model, (ae, se, err, actual_sum, ape, nz, n) in common_sums.items():
        row = report.loc[model]
        np.testing.assert_allclose(
            [row.mae, row.rmse, row.bias, row.wape, row.mape],
            [
                ae / n,
                np.sqrt(se / n),
                err / n,
                100 * ae / actual_sum,
                100 * ape / nz,
            ],
        )
        matched = (
            pd.read_csv(out / "metrics.csv")
            .query("family=='all' and group=='all' and model==@model")
            .iloc[0]
        )
        mae_sum, se_sum, bias_sum, actual_sum, ape_sum, nonzero_count, row_count = (
            expected_sums[model]
        )
        assert matched.matched == row_count
        assert matched.mae == pytest.approx(mae_sum / row_count)
        assert matched.rmse == pytest.approx(np.sqrt(se_sum / row_count))
        assert matched.bias == pytest.approx(bias_sum / row_count)
        assert matched.wape == pytest.approx(100 * mae_sum / actual_sum)
        assert matched.mape == pytest.approx(100 * ape_sum / nonzero_count)

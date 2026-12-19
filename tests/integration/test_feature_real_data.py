import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from freshmind.data.acquisition import sha256
from freshmind.features.history import KEY, SALE, STOCK
from freshmind.features.pipeline import END, ONE, build, read_source

pytestmark = pytest.mark.real_data


@pytest.mark.parametrize("scope", ["sample", "development"])
def test_published_prefix(scope):
    root = Path(__file__).resolve().parents[2]
    out = build(root, scope, batch_size=8192)
    m = json.loads((out / "manifest.json").read_bytes())
    for name, expected in m["sha256"].items():
        assert sha256(out / name) == expected
    file, _, _, _ = read_source(root, scope)
    with file:
        data = file.read(
            columns=[*KEY, SALE, STOCK, "local_date", "first_category_id"]
        ).to_pandas()
    cutoff = pd.Timestamp(END)
    dates = pd.to_datetime(data.local_date)
    day = data.loc[dates == cutoff].set_index(KEY).sort_index()
    window = data.loc[dates > cutoff - pd.Timedelta(days=7)]
    inf = pd.read_parquet(out / "inference.parquet").set_index(KEY)
    assert inf.index.is_unique and inf.target_date.eq(pd.Timestamp(END + ONE)).all()
    pd.testing.assert_series_equal(inf.sales_lag_1, day[SALE], check_names=False)
    for name, expected in [
        ("sales_mean_7", window.groupby(KEY)[SALE].mean()),
        ("stockout_fraction_7", window.groupby(KEY)[STOCK].mean() / 16),
    ]:
        pd.testing.assert_series_equal(inf[name], expected, check_names=False)
    for level, key in [
        ("store", "store_id"),
        ("product", "product_id"),
        ("category", "first_category_id"),
    ]:
        means = window.groupby(key)[SALE].mean()
        keys = day[key] if level == "category" else day.index.get_level_values(key)
        assert inf[f"{level}_mean_7"].to_numpy() == pytest.approx(
            means.reindex(keys).to_numpy()
        )
    assert m["rows"]["labels"] == len(data) == m["rows"]["eligibility"]
    assert m["rows"]["historical"] == len(data) - len(inf)
    assert SALE not in inf and STOCK not in inf
    with (
        pq.ParquetFile(out / "historical.parquet") as features,
        pq.ParquetFile(out / "labels.parquet") as labels,
    ):
        for i in range(features.num_row_groups):
            cols = [*KEY, "target_date"]
            keys = features.read_row_group(i, columns=cols)
            assert keys.equals(labels.read_row_group(i + 1, columns=cols))
            assert not keys.to_pandas().duplicated().any()

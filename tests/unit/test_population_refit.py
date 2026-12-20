import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def test_disk_only_population_input_alignment(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts/refit_ml_population.py"
    functions = runpy.run_path(str(script))
    source = tmp_path / "source"
    source.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    predictors = []
    labels = []
    for day in range(3):
        frame = pd.DataFrame(
            dict(
                store_id=[1, 2],
                product_id=[3, 3],
                target_date=pd.Timestamp("2024-03-29") + pd.Timedelta(days=day),
                lag=[day + 1.0, day + 2.0],
            )
        )
        predictors.append(frame)
        labels.append(frame.rename(columns={"lag": "observed_sales_window"}))
    for name, frames in (("predictors", predictors), ("labels", labels)):
        with pq.ParquetWriter(
            source / f"{name}.parquet",
            pa.Table.from_pandas(frames[0], preserve_index=False).schema,
        ) as writer:
            for frame in frames:
                writer.write_table(pa.Table.from_pandas(frame, preserve_index=False))
    hashes = functions["prepare"](scratch, source, ["lag"], 3, 2, 2)
    assert set(hashes) == {"x", "y"}
    np.testing.assert_array_equal(np.load(scratch / "x.npy")[:, 0], [1, 2, 3, 4])
    np.testing.assert_array_equal(np.load(scratch / "y.npy"), [1, 2, 3, 4])
    assert functions["projection"]("ridge", 3_100_000, 57, 300_000_000) < 2_250_000_000

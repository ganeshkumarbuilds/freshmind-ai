import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from freshmind.data.acquisition import sha256
from freshmind.features.history import SALE, STOCK
from freshmind.reconstruction.loading import DATES, verify_artifact


def publish(folder, **metadata):
    (folder / "manifest.json").write_text(
        json.dumps(
            dict(metadata, physical={p.name: sha256(p) for p in folder.iterdir()})
        )
    )


def test_matched_scoring(tmp_path):
    pytest.importorskip("torch")
    from freshmind.deep_learning.evaluation import score
    from freshmind.deep_learning.pipeline import FOLDS, SOURCE

    members = pd.DataFrame(dict(store_id=[1, 2], product_id=[1, 2]))
    source = tmp_path / SOURCE
    source.mkdir(parents=True)
    daily = members.assign(
        **{SALE: [1.0, 2.0], STOCK: [0, 8]}, insufficient_hours=[0, 1]
    )
    first = pa.Table.from_pandas(daily, preserve_index=False)
    with pq.ParquetWriter(source / "daily.parquet", first.schema) as writer:
        for _ in DATES:
            writer.write_table(first)
    publish(source, lineage=dict(membership_count=2, phase7_baseline_run="fixture"))
    root = tmp_path / "data/processed/reconstruction-v1"
    features = root / "features-development-2f3e5fabb1-94e951c371"
    features.mkdir()
    first = pa.Table.from_pandas(
        members.assign(
            target_date=DATES[1],
            stockout_fraction_28=[0.05, 0.4],
            sales_mean_28=[1.0, 3.0],
        ),
        preserve_index=False,
    )
    with pq.ParquetWriter(features / "predictors.parquet", first.schema) as writer:
        for day in DATES[1:]:
            writer.write_table(
                pa.Table.from_pandas(
                    members.assign(
                        target_date=day,
                        stockout_fraction_28=[0.05, 0.4],
                        sales_mean_28=[1.0, 3.0],
                    ),
                    preserve_index=False,
                )
            )
    publish(features)
    base = tmp_path / "data/processed/baselines-v1/fixture"
    base.mkdir(parents=True)
    pd.concat(
        [
            members.assign(target_date=day, prediction=[1.2, 2.2], model="ma7")
            for day in DATES[42:]
        ]
    ).to_parquet(base / "predictions.parquet", index=False)
    publish(base)
    prior = (
        tmp_path
        / "data/processed/ml-full-population/development-causal-replay-v1-cf5bd6e68f94"
    )
    recovered = root / "forecast-development-features-development-2f3e5fabb1-94e951c371"
    output = tmp_path / "output"
    output.mkdir()
    for fold, cutoff in FOLDS:
        days = DATES[cutoff + 1 : cutoff + 8] if fold else [pd.Timestamp("2024-05-30")]
        for experiment in ("A", "B", "C", "DL-A", "DL-B") if fold else ("DL-A", "DL-B"):
            folder = (
                prior / f"fold-{fold}-A-ridge"
                if experiment == "A"
                else recovered / f"fold-{fold}-{experiment}"
                if experiment in ("B", "C")
                else output / f"development-{experiment}-fold-{fold}"
            )
            folder.mkdir(parents=True)
            error = 0.1 if experiment.startswith("DL") else 0.2
            pd.concat(
                [
                    members.assign(target_date=day, prediction=[1 + error, 2 + error])
                    for day in days
                ]
            ).to_parquet(folder / "predictions.parquet", index=False)
            (folder / "weights.pt").write_bytes(b"fixture")
            publish(folder, identity={"source_sha256": "fixture"})
    evaluation = score(tmp_path, output)
    assert score(tmp_path, output) == evaluation
    receipt = verify_artifact(evaluation)
    assert receipt["validation_rows"] == 84 and receipt["inference_rows"] == 4
    assert receipt["decisions"]["DL-A"]["adopted"]
    report = pd.read_csv(evaluation / "metrics.csv")
    assert report.query("fold == 'pooled' and cohort == 'all'").targets.eq(42).all()

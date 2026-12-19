import json
from datetime import timedelta

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from freshmind.data.acquisition import sha256
from freshmind.features import pipeline
from freshmind.features.history import CATEGORY, CONTEXT, KEY, SALE, STOCK
from freshmind.preprocessing.schema import DAILY_SCHEMA


def fixture(root, change=0):
    base = (
        root
        / "data/processed/freshretailnet-50k"
        / pipeline.REVISION
        / "schema-1.0/sample"
    )
    base.mkdir(parents=True, exist_ok=True)
    rows = []
    for offset in (0, 1, 2):
        for store in (2, 1):
            values = {}
            for field in DAILY_SCHEMA:
                typ = field.type
                values[field.name] = (
                    []
                    if pa.types.is_list(typ)
                    else "fixture"
                    if pa.types.is_string(typ)
                    else False
                    if pa.types.is_boolean(typ)
                    else 1
                )
            values.update(
                local_date=pipeline.START + timedelta(days=offset), store_id=store
            )
            changed = change if offset >= 1 else 0
            values.update(
                {SALE: store + changed, STOCK: changed, CATEGORY: 1 + changed}
            )
            for name in CONTEXT:
                values[name] = changed
            rows.append(values)
    path = base / "daily.parquet"
    pq.write_table(pa.Table.from_pylist(rows[::-1], schema=DAILY_SCHEMA), path)
    m = dict(
        output_sha256={"daily": sha256(path)},
        output_rows={"daily": len(rows)},
        scope="sample",
        source_revision=pipeline.REVISION,
        schema_version="1.0",
        cutoff=str(pipeline.END),
        artifact_path=base.relative_to(root).as_posix(),
    )
    manifest = base / "preprocessing-manifest.json"
    manifest.write_text(json.dumps(m))
    config = root / "configs/features.toml"
    config.parent.mkdir(exist_ok=True)
    config.write_text(
        f'[sample]\ndirectory="sample"\nmanifest_sha256="{sha256(manifest)}"\n'
    )
    return path


def test_publication_causality_and_corruption(tmp_path, monkeypatch):
    path = fixture(tmp_path)
    out = pipeline.build(tmp_path, "sample", 1)
    assert pipeline.build(tmp_path, "sample", 5) == out
    pred = pd.read_parquet(out / "historical.parquet")
    labels = pd.read_parquet(out / "labels.parquet")
    meta = json.loads((out / "manifest.json").read_text())
    assert len(labels) == 6 and len(pred) == 4 and meta["unavailable_history"] == 2
    assert pred.set_index(KEY + ["target_date"]).index.is_unique
    assert set(meta["predictors"]).isdisjoint([*KEY, SALE, STOCK, "target_date"])
    inf = pd.read_parquet(out / "inference.parquet")
    assert SALE not in inf and inf.sales_count_28.eq(0).all()
    fixture(tmp_path, 1)
    other = pipeline.build(tmp_path, "sample")
    mutated = pd.read_parquet(other / "historical.parquet")
    pd.testing.assert_frame_equal(pred.iloc[:2], mutated.iloc[:2])
    assert pd.read_parquet(other / "labels.parquet")[SALE].sum() != labels[SALE].sum()
    (other / "labels.parquet").write_bytes(b"damage")
    with pytest.raises(ValueError, match="Published"):
        pipeline.build(tmp_path, "sample")

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(pipeline.History, "predict", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.build(tmp_path, "sample")
    assert set(out.parent.iterdir()) == {out, other}
    assert sha256(out / "labels.parquet") == meta["sha256"]["labels.parquet"]
    path.write_bytes(b"damage")
    with pytest.raises(ValueError, match="checksum"):
        pipeline.read_source(tmp_path, "sample")


@pytest.mark.parametrize("case", ["late", "duplicate", "infinite", "single_day"])
def test_input_guards_and_single_day(tmp_path, case):
    path = fixture(tmp_path)
    data = pq.read_table(path).to_pylist()
    if case == "late":
        data[0]["local_date"] = pipeline.END + timedelta(days=1)
    elif case == "duplicate":
        data.append(data[0])
    elif case == "infinite":
        data[-1]["discount"] = float("inf")
    else:
        data = data[:2]
    pq.write_table(pa.Table.from_pylist(data, schema=DAILY_SCHEMA), path)
    manifest = path.parent / "preprocessing-manifest.json"
    old = sha256(manifest)
    m = json.loads(manifest.read_bytes())
    m["output_sha256"]["daily"] = sha256(path)
    m["output_rows"]["daily"] = len(data)
    manifest.write_text(json.dumps(m))
    config = tmp_path / "configs/features.toml"
    config.write_text(config.read_text().replace(old, sha256(manifest)))
    if case == "single_day":
        out = pipeline.build(tmp_path, "sample")
        assert pd.read_parquet(out / "historical.parquet").empty
        assert len(pd.read_parquet(out / "inference.parquet")) == len(data)
    else:
        message = {"late": "prefix", "duplicate": "key", "infinite": "Nonfinite"}[case]
        with pytest.raises(ValueError, match=message):
            pipeline.build(tmp_path, "sample")

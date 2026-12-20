import json
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from freshmind.data.acquisition import sha256
from freshmind.data.schema import IDS, SCHEMA, WEATHER
from freshmind.features.history import CATEGORY, CONTEXT, KEY, SALE, STOCK, History
from freshmind.features.registry import registry
from freshmind.forecasting import ml_pipeline
from freshmind.forecasting.inference import load_bundle
from freshmind.forecasting.ml_models import (
    MODEL_NAMES,
    candidate_parameters,
    feature_sets,
)
from freshmind.forecasting.training import FEATURE_START, row_slice

ROOT = Path(__file__).resolve().parents[2]


def _raw_row(store, product, target, sales=None, flags=None, **changes):
    sales = [0.0] * 24 if sales is None else list(sales)
    flags = [0] * 24 if flags is None else list(flags)
    row = {
        "city_id": 1,
        "store_id": store,
        "management_group_id": 1,
        "first_category_id": 7,
        "second_category_id": 8,
        "third_category_id": 9,
        "product_id": product,
        "dt": target,
        "sale_amount": sum(sales),
        "hours_sale": sales,
        "stock_hour6_22_cnt": sum(flags[6:22]),
        "hours_stock_status": flags,
        "discount": 1.25,
        "holiday_flag": 0,
        "activity_flag": 1,
        "precpt": None,
        "avg_temperature": 20.0,
        "avg_humidity": 45.0,
        "avg_wind_level": 2.0,
    }
    row.update(changes)
    return row


def _target_file(tmp_path, rows):
    path = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path)
    members = pd.MultiIndex.from_tuples(
        sorted(
            {
                (row["store_id"], row["product_id"])
                for row in rows
                if row["dt"] == "2024-05-09"
            }
        ),
        names=KEY,
    )
    catalog = pd.Series([7.0] * len(members), index=members, dtype=float, name=CATEGORY)
    return path, members, catalog


def test_frozen_configuration_and_resource_gate(monkeypatch, tmp_path):
    config, _ = ml_pipeline.load_configuration(ROOT)
    assert {name: len(names) for name, names in feature_sets(config).items()} == {
        "A": 18,
        "B": 57,
    }

    monkeypatch.setattr(
        ml_pipeline.shutil, "disk_usage", lambda _: SimpleNamespace(free=4_000_000_000)
    )
    monkeypatch.setattr(
        ml_pipeline.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=2_499_999_999),
    )
    with pytest.raises(RuntimeError, match="headroom"):
        ml_pipeline.check_resource_headroom(tmp_path, "development", config)
    with pytest.raises(ValueError, match="Unsupported"):
        ml_pipeline.check_resource_headroom(tmp_path, "invalid", config)


def test_feature_day_uses_history_through_the_previous_close():
    members = pd.MultiIndex.from_tuples([(1, 10), (2, 20)], names=KEY)
    frame = pd.DataFrame(
        {
            CATEGORY: [7, 7],
            SALE: [1.5, 0.0],
            STOCK: [2, 0],
            **{name: [1.0, np.nan] for name in CONTEXT},
        },
        index=members,
    )
    history = History()
    history.observe(date(2024, 5, 8), frame)

    output, features, values = ml_pipeline._feature_day(
        history,
        date(2024, 5, 9),
        members,
        tuple(
            __import__("freshmind.features.registry", fromlist=["registry"]).registry()
        ),
    )

    assert len(output) == len(members)
    assert features.shape == (2, 57)
    assert values.dtype == np.float32
    assert output.forecast_origin_date.eq(pd.Timestamp("2024-05-08")).all()
    assert output.history_cutoff.eq(pd.Timestamp("2024-05-08")).all()
    assert "observed_sales_window" not in features
    assert output.target_date.eq(pd.Timestamp("2024-05-09")).all()


def test_target_reader_uses_exact_selling_window_and_ignores_later_rows(tmp_path):
    sales = [0.0] * 24
    flags = [0] * 24
    sales[5], sales[6], sales[21], sales[22] = 9.0, 2.0, 3.0, 8.0
    flags[6] = flags[21] = 1
    path, members, catalog = _target_file(
        tmp_path,
        [
            _raw_row(1, 10, "2024-05-09", sales, flags),
            _raw_row(2, 20, "2024-05-09"),
            _raw_row(1, 10, "2024-05-30", [999.0] * 24),
        ],
    )

    result = ml_pipeline._read_target_day(
        path, date(2024, 5, 9), members, catalog, batch_size=1
    )

    assert result.loc[(1, 10), SALE] == 5.0
    assert result.loc[(1, 10), STOCK] == 2
    assert result.loc[(1, 10), "discount"] == 1.25
    assert len(result) == 2
    assert result.loc[(1, 10), "precpt"] != result.loc[(1, 10), "precpt"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"hours_sale": [0.0] * 23}, "Invalid hourly values"),
        ({"hours_stock_status": [2] * 24}, "Invalid hourly values"),
        ({"avg_temperature": float("inf")}, "Infinite historical context"),
    ],
)
def test_target_reader_rejects_malformed_nonfinite_and_invalid_inputs(
    tmp_path, changes, message
):
    path, members, catalog = _target_file(
        tmp_path, [_raw_row(1, 10, "2024-05-09", **changes)]
    )

    with pytest.raises(ValueError, match=message):
        ml_pipeline._read_target_day(
            path, date(2024, 5, 9), members, catalog, batch_size=1
        )


def test_target_reader_rejects_cross_batch_duplicates_and_changed_membership(tmp_path):
    path, members, catalog = _target_file(
        tmp_path,
        [
            _raw_row(1, 10, "2024-05-09"),
            _raw_row(1, 10, "2024-05-09", discount=2.0),
        ],
    )
    with pytest.raises(ValueError, match="keys or category"):
        ml_pipeline._read_target_day(
            path, date(2024, 5, 9), members, catalog, batch_size=1
        )

    path, members, catalog = _target_file(
        tmp_path, [_raw_row(1, 10, "2024-05-09", first_category_id=12)]
    )
    with pytest.raises(ValueError, match="keys or category"):
        ml_pipeline._read_target_day(
            path, date(2024, 5, 9), members, catalog, batch_size=1
        )


def test_target_reader_rejects_empty_and_reserved_inputs(tmp_path):
    path, members, catalog = _target_file(tmp_path, [_raw_row(1, 10, "2024-05-09")])
    with pytest.raises(ValueError, match="out-of-bound"):
        ml_pipeline._read_target_day(
            path, date(2024, 5, 30), members, catalog, batch_size=1
        )
    eval_path = tmp_path / "eval.parquet"
    eval_path.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="Unapproved"):
        ml_pipeline._read_target_day(
            eval_path, date(2024, 5, 9), members, catalog, batch_size=1
        )

    empty = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist([], schema=SCHEMA), empty)
    with pytest.raises(ValueError, match="No training observations"):
        ml_pipeline._read_target_day(
            empty, date(2024, 5, 9), members, catalog, batch_size=1
        )


def test_training_matrix_writers_require_contiguous_complete_dates():
    matrix = np.zeros((2, 57), dtype=np.float32)
    assert (
        ml_pipeline._store_feature_row(
            np.zeros((3 * 57,), dtype=np.float32).reshape(3, 57),
            date(2024, 3, 29),
            matrix[:1],
            series_count=1,
            feature_cursor=0,
        )
        == 1
    )
    labels = pd.DataFrame({SALE: [1.0], STOCK: [2]})
    label_values = np.zeros(3)
    stock_values = np.zeros(3)
    assert (
        ml_pipeline._store_label_row(
            label_values, stock_values, date(2024, 3, 29), labels, 1, 0
        )
        == 1
    )
    np.testing.assert_array_equal(label_values[:1], [1.0])
    np.testing.assert_array_equal(stock_values[:1], [2])
    with pytest.raises(ValueError, match="contiguous"):
        ml_pipeline._store_feature_row(
            np.zeros((3, 57)),
            date(2024, 3, 30),
            matrix[:1],
            series_count=1,
            feature_cursor=0,
        )


def test_emit_normalizes_datetime_units_across_appended_batches(tmp_path):
    writers = {}
    hashes = {}
    row_counts = {}
    with ExitStack() as stack:
        ml_pipeline._emit(
            "dates",
            pd.DataFrame(
                {
                    "target_date": pd.Series(["2024-05-09"], dtype="datetime64[ns]"),
                    STOCK: pd.Series([2], dtype="int8"),
                }
            ),
            tmp_path,
            writers,
            hashes,
            row_counts,
            stack,
        )
        ml_pipeline._emit(
            "dates",
            pd.DataFrame(
                {
                    "target_date": pd.Series(["2024-05-10"], dtype="datetime64[s]"),
                    STOCK: pd.Series([3], dtype="int64"),
                }
            ),
            tmp_path,
            writers,
            hashes,
            row_counts,
            stack,
        )

    written = pq.read_table(tmp_path / "dates.parquet")
    assert written.num_rows == 2
    assert written.schema.field("target_date").type == pa.timestamp("ns")
    assert written.schema.field(STOCK).type == pa.int8()


def test_tuning_requires_inner_labels_to_be_revealed():
    config, _ = ml_pipeline.load_configuration(ROOT)
    names = tuple(registry())
    series_count = 2
    capacity = 62 * series_count
    rng = np.random.default_rng(42)
    x = rng.normal(size=(capacity, len(names))).astype(np.float32)
    x[::5, 2] = np.nan
    y = rng.uniform(0.1, 3.0, size=capacity).astype(np.float32)
    fold = config["folds"][1]
    historical_stop = row_slice(
        FEATURE_START.isoformat(), fold["inner_training_end"], series_count
    ).stop

    with pytest.raises(ValueError, match="strictly earlier"):
        ml_pipeline._tune_fold(
            config,
            fold,
            x,
            y,
            historical_stop,
            series_count,
            names,
        )


def test_tuning_selects_small_candidate_set_on_group_a():
    config, _ = ml_pipeline.load_configuration(ROOT)
    names = tuple(registry())
    series_count = 2
    capacity = 62 * series_count
    rng = np.random.default_rng(7)
    x = rng.normal(size=(capacity, len(names))).astype(np.float32)
    x[::7, 3] = np.nan
    y = rng.uniform(0.1, 2.0, size=capacity).astype(np.float32)
    fold = config["folds"][0]
    revealed = row_slice(FEATURE_START.isoformat(), "2024-05-08", series_count).stop

    selected, records = ml_pipeline._tune_fold(
        config, fold, x, y, revealed, series_count, names
    )

    assert set(selected) == set(MODEL_NAMES)
    assert len(records) == sum(
        len(candidate_parameters(model, config)) for model in MODEL_NAMES
    )
    assert all(row["selected_feature_set"] == "A" for row in records)
    assert all(
        row["inner_validation_end"] < fold["validation_start"] for row in records
    )
    assert all(
        sum(row["selected"] for row in records if row["model"] == model) == 1
        for model in MODEL_NAMES
    )


def test_tuning_uses_absolute_bias_before_candidate_order(monkeypatch):
    config, _ = ml_pipeline.load_configuration(ROOT)
    fold = config["folds"][0]
    series_count = 1
    names = tuple(registry())
    x = np.zeros((62, len(names)), dtype=np.float32)
    y = np.full(62, 2.0, dtype=np.float32)

    monkeypatch.setattr(ml_pipeline, "MODEL_NAMES", ("ridge",))
    monkeypatch.setattr(
        ml_pipeline,
        "candidate_parameters",
        lambda model_name, _: [{"candidate": 0}, {"candidate": 1}],
    )

    def fake_fit(model_name, parameters, x_train, y_train, x_validation):
        prediction = np.full(len(x_validation), 3.0)
        if parameters["candidate"] == 1:
            prediction[1::2] = 1.0
        return object(), prediction

    monkeypatch.setattr(ml_pipeline, "_fit_candidate", fake_fit)
    label_cursor = row_slice(FEATURE_START.isoformat(), "2024-05-08", series_count).stop
    selected, records = ml_pipeline._tune_fold(
        config, fold, x, y, label_cursor, series_count, names
    )

    assert selected["ridge"] == {"candidate": 1}
    assert records[1]["selected"] is True
    assert records[1]["absolute_bias"] < records[0]["absolute_bias"]


def test_bounded_matrix_selection_cleanup(tmp_path):
    source = np.arange(120, dtype=np.float32).reshape(20, 6)
    source.setflags(write=False)
    names = tuple("abcdef")
    with ml_pipeline._matrix_columns(
        source, slice(3, 17), names, ("f", "b"), directory=tmp_path, batch_size=3
    ) as selected:
        assert isinstance(selected, np.memmap)
        assert selected.dtype == np.float32
        np.testing.assert_array_equal(selected, source[3:17][:, [5, 1]])
        assert len(list(tmp_path.iterdir())) == 1
    assert not list(tmp_path.iterdir())
    with pytest.raises(RuntimeError, match="fixture"):
        with ml_pipeline._matrix_columns(
            source, slice(3, 17), names, ("f", "b"), directory=tmp_path, batch_size=3
        ):
            raise RuntimeError("fixture")
    assert not list(tmp_path.iterdir())
    with ml_pipeline._matrix_columns(
        source, slice(3, 17), names, names, directory=tmp_path
    ) as selected:
        assert np.shares_memory(selected, source)
    np.testing.assert_array_equal(
        source, np.arange(120, dtype=np.float32).reshape(20, 6)
    )


def test_prior_development_fit_is_verified_and_versioned(tmp_path):
    import joblib

    identity = dict(
        lineage={"implementation_sha256": "new", "source": "fixture"},
        scope="development",
        fold=1,
        feature_set="A",
    )
    prior = dict(
        identity,
        lineage=dict(
            identity["lineage"],
            implementation_sha256=ml_pipeline.COMPATIBLE_DEVELOPMENT_IMPLEMENTATION,
        ),
    )
    params = {"alpha": 1.0}
    estimator = ml_pipeline.make_estimator("ridge", params).fit(
        np.arange(12, dtype=np.float32).reshape(6, 2), np.arange(6, dtype=np.float32)
    )
    folder = tmp_path / "unit"
    folder.mkdir()
    path = folder / "model.joblib"
    joblib.dump(estimator, path)
    (folder / "receipt.json").write_text(
        json.dumps(
            dict(
                request=dict(identity=prior, model="ridge", parameters=params),
                sha256=sha256(path),
            )
        )
    )
    assert ml_pipeline._prior_development_fit(
        tmp_path, identity, "ridge", params, 2
    ) == (prior, 6)
    assert ml_pipeline._prior_development_fit(
        tmp_path, identity, "ridge", {"alpha": 10.0}, 2
    ) == (None, None)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        ml_pipeline._prior_development_fit(tmp_path, identity, "ridge", params, 2)


def test_model_fit_serialization_and_champion_selection(tmp_path):
    config, _ = ml_pipeline.load_configuration(ROOT)
    names = tuple(registry())
    x = np.random.default_rng(2).normal(size=(20, len(names))).astype(np.float32)
    y = np.linspace(0.1, 2.0, 20, dtype=np.float32)
    rows = slice(0, 20)
    first_features = pd.DataFrame(x[:2], columns=names)
    lineage = {
        "membership_fingerprint": "member-fingerprint",
        "training_sha256": "source-fingerprint",
        "feature_registry_sha256": "registry-fingerprint",
        "configuration_sha256": "configuration-fingerprint",
    }
    bundle, record = ml_pipeline._train_model(
        tmp_path,
        "sample",
        1,
        "2024-05-08",
        "linear_regression",
        "A",
        candidate_parameters("linear_regression", config)[0],
        x,
        y,
        rows,
        2,
        names,
        first_features,
        config,
        lineage,
    )
    assert record["serialized_prediction_verified"] is True
    assert load_bundle(
        tmp_path / record["artifact"], feature_sets(config)["A"], "sample"
    )

    leaderboard = pd.DataFrame(
        [
            {
                "candidate_type": "statistical",
                "feature_set": "statistical_baseline",
                "model": "ma7",
                "coverage_pct": 100.0,
                "wape": 36.0,
                "mae": 0.3,
                "absolute_bias": 0.02,
            },
            {
                "candidate_type": "machine_learning",
                "feature_set": "A",
                "model": "linear_regression",
                "coverage_pct": 100.0,
                "wape": 39.0,
                "mae": 0.4,
                "absolute_bias": 0.01,
            },
            {
                "candidate_type": "machine_learning",
                "feature_set": "B",
                "model": "ridge",
                "coverage_pct": 100.0,
                "wape": 35.0,
                "mae": 0.31,
                "absolute_bias": 0.03,
            },
        ]
    )
    selected = ml_pipeline._select_champions(leaderboard)
    assert selected["overall"]["candidate_type"] == "machine_learning"
    assert selected["overall"]["feature_set"] == "B"
    assert selected["best_group_a"]["model"] == "linear_regression"


def test_sample_selection_loader_verifies_physical_artifacts(tmp_path):
    parent = tmp_path / "data" / "processed" / "ml-v1"
    folder = parent / "sample-frozen"
    folder.mkdir(parents=True)
    artifact = folder / "tuning.csv"
    artifact.write_text("verified", encoding="utf-8")
    selected = {
        str(fold): {model: {"seed": 42} for model in MODEL_NAMES} for fold in (1, 2, 3)
    }
    manifest = {
        "status": "complete",
        "scope": "sample",
        "configuration_sha256": "config",
        "implementation_sha256": "implementation",
        "lineage": {"training_sha256": "training"},
        "selected_parameters": selected,
        "physical": {"tuning.csv": sha256(artifact)},
        "run": "sample-frozen",
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    path, loaded, parameters = ml_pipeline._read_sample_selections(
        tmp_path, "config", "implementation", "training"
    )

    assert path == folder
    assert loaded["run"] == "sample-frozen"
    assert parameters[3]["ridge"] == {"seed": 42}
    artifact.write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        ml_pipeline._read_sample_selections(
            tmp_path, "config", "implementation", "training"
        )


def test_existing_artifact_reuse_accepts_timing_differences_but_checks_integrity(
    tmp_path,
):
    run = "sample-frozen"
    final = tmp_path / run
    final.mkdir()
    payload = final / "metrics.csv"
    payload.write_text("measured timing differs per run", encoding="utf-8")
    logical = {"predictions": "stable-logical-fingerprint"}
    manifest = {
        "status": "complete",
        "run": run,
        "logical": logical,
        "physical": {"metrics.csv": sha256(payload)},
        "resources": {"runtime_seconds": 1.0},
    }
    (final / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    ml_pipeline._verify_existing_artifact(final, run, logical)

    payload.write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupted"):
        ml_pipeline._verify_existing_artifact(final, run, logical)


def test_fit_resource_budget_stops_when_process_limit_is_exceeded(monkeypatch):
    config, _ = ml_pipeline.load_configuration(ROOT)
    monkeypatch.setattr(
        ml_pipeline.psutil,
        "Process",
        lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=2_500_000_001)),
    )
    monkeypatch.setattr(
        ml_pipeline.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=1_000_000_000),
    )

    with pytest.raises(RuntimeError, match="memory budget"):
        ml_pipeline._check_fit_budget("development", config)


def test_raw_schema_contract_matches_registered_context_columns():
    assert set(SCHEMA.names).issuperset(
        {*IDS, *KEY, CATEGORY, *CONTEXT, *WEATHER, "hours_sale", "hours_stock_status"}
    )

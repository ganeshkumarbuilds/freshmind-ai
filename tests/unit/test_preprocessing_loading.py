import hashlib
import json
from datetime import date, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from freshmind.data.schema import SCHEMA


def _row(store, product, day):
    return {
        "city_id": 1,
        "store_id": store,
        "management_group_id": 3,
        "first_category_id": 4,
        "second_category_id": 5,
        "third_category_id": 6,
        "product_id": product,
        "dt": day,
        "sale_amount": 0.0,
        "hours_sale": [0.0] * 24,
        "stock_hour6_22_cnt": 0,
        "hours_stock_status": [0] * 24,
        "discount": 0.5,
        "holiday_flag": 0,
        "activity_flag": 0,
        "precpt": 1.0,
        "avg_temperature": 20.0,
        "avg_humidity": 70.0,
        "avg_wind_level": 1.0,
    }


@pytest.fixture
def verified_local_release(tmp_path, monkeypatch):
    from freshmind.preprocessing import loading

    raw_root = tmp_path / "data" / "raw"
    interim_root = tmp_path / "data" / "interim"
    raw_dir = raw_root / loading.REVISION
    interim_dir = interim_root / loading.REVISION
    raw_dir.mkdir(parents=True)
    interim_dir.mkdir(parents=True)

    train_path = raw_dir / "train.parquet"
    pq.write_table(
        pa.Table.from_pylist([_row(1, 1001, loading.START)], schema=SCHEMA), train_path
    )
    train_digest = hashlib.sha256(train_path.read_bytes()).hexdigest()
    train_spec = {
        "sha256": train_digest,
        "size": train_path.stat().st_size,
        "rows": 1,
        "path": "train.parquet",
    }

    series = [[store, 1000 + store] for store in range(1, 101)]
    start = date.fromisoformat(loading.START)
    sample_rows = [
        _row(store, product, (start + timedelta(days=offset)).isoformat())
        for store, product in series
        for offset in range(90)
    ]
    staged_sample = interim_dir / "synthetic-sample.parquet"
    pq.write_table(pa.Table.from_pylist(sample_rows, schema=SCHEMA), staged_sample)
    sample_digest = hashlib.sha256(staged_sample.read_bytes()).hexdigest()
    sample_name = f"train-sample-{sample_digest}.parquet"
    sample_path = interim_dir / sample_name
    staged_sample.replace(sample_path)
    monkeypatch.setattr(loading, "SAMPLE_FILE", sample_name)

    membership = {
        "source_revision": loading.REVISION,
        "source_sha256": train_digest,
        "seed": 42,
        "start": loading.START,
        "end": loading.TRAIN_END,
        "rows": 9000,
        "series_count": 100,
        "series": series,
        "file": sample_name,
        "sha256": sample_digest,
        "bytes": sample_path.stat().st_size,
    }
    member = {key: value for key, value in membership.items() if key != "series"}
    (interim_dir / "membership.json").write_text(
        json.dumps(membership), encoding="utf-8"
    )
    (interim_dir / "dataset-manifest.json").write_text(
        json.dumps(
            {
                "revision": loading.REVISION,
                "files": {
                    "train": {
                        "sha256": train_digest,
                        "expected_sha256": train_digest,
                        "rows": 1,
                        "bytes": train_path.stat().st_size,
                    }
                },
                "sample": member,
            }
        ),
        encoding="utf-8",
    )
    (raw_dir / "train.json").write_text(
        json.dumps(
            {
                "revision": loading.REVISION,
                "expected_sha256": train_digest,
                "actual_sha256": train_digest,
            }
        ),
        encoding="utf-8",
    )
    config = {
        "revision": loading.REVISION,
        "raw_root": str(raw_root.relative_to(tmp_path)),
        "interim_root": str(interim_root.relative_to(tmp_path)),
        "files": {"train": train_spec},
    }
    monkeypatch.setattr(loading, "settings", lambda _path: config)
    return loading, tmp_path, train_path, sample_path, membership


def test_verify_inputs_checks_full_training_provenance_and_sample_membership(
    verified_local_release,
):
    loading, root, train_path, sample_path, membership = verified_local_release

    sample = loading.verify_inputs(root, "sample")
    training = loading.verify_inputs(root, "development")

    assert sample["input"]["path"] == sample_path
    assert sample["input"]["sha256"] == membership["sha256"]
    assert sample["sample_sha256"] == membership["sha256"]
    assert len(sample["sample_series"]) == 100
    assert sample["sample_membership_fingerprint"] == loading.sha256_membership(
        membership["series"]
    )
    assert training["input"]["path"] == train_path
    assert training["train_path"] == train_path
    assert (
        training["train_sha256"] == hashlib.sha256(train_path.read_bytes()).hexdigest()
    )


def test_verify_inputs_can_bound_membership_reads_to_authorized_cutoff(
    verified_local_release,
):
    loading, root, *_ = verified_local_release

    sample = loading.verify_inputs(root, "sample", membership_cutoff="2024-05-29")

    assert sample["membership_cutoff"] == "2024-05-29"
    assert len(sample["sample_series"]) == 100
    with pytest.raises(ValueError, match="cutoff"):
        loading.verify_inputs(root, "sample", membership_cutoff="not-a-date")


def test_verify_inputs_rejects_bad_seed_scope_and_release(verified_local_release):
    loading, root, *_ = verified_local_release

    with pytest.raises(ValueError, match="pinned release"):
        loading.verify_inputs(root, "sample", seed=7)
    with pytest.raises(ValueError, match="Unsupported preprocessing scope"):
        loading.verify_inputs(root, "evaluation")


def test_check_file_rejects_missing_checksum_mismatch_and_eval_path(tmp_path):
    from freshmind.preprocessing.loading import _check_file

    with pytest.raises(FileNotFoundError):
        _check_file(tmp_path / "missing.parquet", {"sha256": "0", "size": 0, "rows": 0})

    source = tmp_path / "source.parquet"
    pq.write_table(
        pa.Table.from_pylist([_row(1, 2, "2024-03-28")], schema=SCHEMA), source
    )
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        _check_file(
            source, {"sha256": "0" * 64, "size": source.stat().st_size, "rows": 1}
        )
    with pytest.raises(ValueError, match="training inputs"):
        _check_file(tmp_path / "eval.parquet", {"sha256": "", "size": 0, "rows": 0})


def test_check_file_rejects_schema_change_even_with_matching_digest(tmp_path):
    from freshmind.preprocessing.loading import _check_file

    source = tmp_path / "wrong-schema.parquet"
    pq.write_table(pa.table({"unexpected": [1]}), source)
    with pytest.raises(ValueError, match="Schema columns"):
        _check_file(
            source,
            {
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "size": source.stat().st_size,
                "rows": 1,
            },
        )


def test_verify_inputs_rejects_tampered_sample_membership(verified_local_release):
    loading, root, _train_path, _sample_path, membership = verified_local_release
    membership["series"].pop()
    (root / "data" / "interim" / loading.REVISION / "membership.json").write_text(
        json.dumps(membership), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="membership provenance"):
        loading.verify_inputs(root, "sample")


@pytest.mark.parametrize(
    ("field", "value", "expected_error"),
    [
        ("store_id", 9999, "unexpected key"),
        ("dt", "2024-06-26", "100 complete series"),
    ],
)
def test_verify_inputs_rejects_sample_rows_outside_exact_membership(
    verified_local_release, field, value, expected_error
):
    loading, root, _train_path, sample_path, membership = verified_local_release
    table = pq.read_table(sample_path)
    column = table[field].to_pylist()
    column[0] = value
    table = table.set_column(
        table.schema.get_field_index(field),
        field,
        pa.array(column, type=table[field].type),
    )
    staged = sample_path.with_name("rewritten-sample.parquet")
    pq.write_table(table, staged)
    digest = hashlib.sha256(staged.read_bytes()).hexdigest()
    new_name = f"train-sample-{digest}.parquet"
    new_path = sample_path.with_name(new_name)
    staged.replace(new_path)
    loading.SAMPLE_FILE = new_name
    membership["file"] = new_name
    membership["sha256"] = digest
    membership["bytes"] = new_path.stat().st_size
    interim_dir = root / "data" / "interim" / loading.REVISION
    (interim_dir / "membership.json").write_text(
        json.dumps(membership), encoding="utf-8"
    )
    dataset_manifest_path = interim_dir / "dataset-manifest.json"
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    dataset_manifest["sample"] = {
        key: value for key, value in membership.items() if key != "series"
    }
    dataset_manifest_path.write_text(json.dumps(dataset_manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=expected_error):
        loading.verify_inputs(root, "sample")


def test_verify_inputs_rejects_stale_train_receipt_and_escaping_roots(
    verified_local_release, monkeypatch
):
    loading, root, _train_path, _sample_path, _membership = verified_local_release
    receipt = root / "data" / "raw" / loading.REVISION / "train.json"
    receipt.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="stale or incompatible"):
        loading.verify_inputs(root, "sample")

    loading, root, *_ = verified_local_release
    original_settings = loading.settings

    def escaping_settings(path):
        config = original_settings(path)
        config["raw_root"] = "../../outside"
        return config

    monkeypatch.setattr(loading, "settings", escaping_settings)
    with pytest.raises(ValueError, match="escapes"):
        loading.verify_inputs(root, "sample")


def test_check_file_rejects_unexpected_row_count(tmp_path):
    from freshmind.preprocessing.loading import _check_file

    source = tmp_path / "source.parquet"
    pq.write_table(
        pa.Table.from_pylist([_row(1, 2, "2024-03-28")], schema=SCHEMA), source
    )
    with pytest.raises(ValueError, match="row count"):
        _check_file(
            source,
            {
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "size": source.stat().st_size,
                "rows": 2,
            },
        )


def test_membership_fingerprint_is_independent_of_order_and_json_whitespace():
    from freshmind.preprocessing.loading import sha256_membership

    pairs = [[2, 20], [1, 10]]
    reordered = [[1, 10], [2, 20]]

    assert sha256_membership(pairs) == sha256_membership(reordered)

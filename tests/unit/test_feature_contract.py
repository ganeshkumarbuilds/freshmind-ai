import json
import tomllib
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from tests.unit.test_feature_artifacts import fixture

from freshmind.data.acquisition import sha256
from freshmind.features import pipeline
from freshmind.features.history import History
from freshmind.features.registry import registry


def test_chronological_configuration():
    root = Path(__file__).resolve().parents[2]
    cfg = tomllib.loads((root / "configs/preprocessing.toml").read_text())["chronology"]
    intervals = [
        ("training_first_day", 42),
        ("validation_1", 7),
        ("validation_2", 7),
        ("validation_3", 7),
        ("calibration", 7),
    ]
    current = pipeline.START
    for name, width in intervals:
        assert date.fromisoformat(cfg[name + "_start"]) == current
        current += timedelta(days=width)
        assert date.fromisoformat(cfg[name + "_end"]) == current - pipeline.ONE
    assert cfg["final_reserved_training_start"] == current.isoformat()
    assert date.fromisoformat(
        cfg["publisher_evaluation_reserved_start"]
    ) == current + timedelta(days=20)


def test_registry_and_invalid_origins():
    entries = registry()
    assert all(v["predictor_eligible"] for v in entries.values())
    raw = {k for k, v in entries.items() if v["family"] == "A"}
    assert len(raw) == 18 and "discount_lag_1" not in raw
    hist = History()
    with pytest.raises(ValueError, match="follow"):
        hist.predict(pipeline.END)
    with pytest.raises(ValueError, match="keys"):
        hist.observe(pipeline.END, pd.DataFrame())


@pytest.mark.parametrize(
    "modification,error",
    [
        ("manifest", "manifest"),
        ("scope", "lineage"),
        ("rows", "schema or count"),
        ("path", "path"),
    ],
)
def test_reject_incompatible_input(tmp_path, modification, error):
    path = fixture(tmp_path)
    manifest = path.parent / "preprocessing-manifest.json"
    config = tmp_path / "configs/features.toml"
    old = sha256(manifest)
    m = json.loads(manifest.read_bytes())
    if modification == "scope":
        m["scope"] = "evaluation"
    elif modification == "rows":
        m["output_rows"]["daily"] += 1
    manifest.write_text(json.dumps(m, indent=1))
    if modification != "manifest":
        config.write_text(config.read_text().replace(old, sha256(manifest)))
    if modification == "path":
        config.write_text(
            config.read_text().replace(
                'directory="sample"', 'directory="../eval.parquet"'
            )
        )
    with pytest.raises(ValueError, match=error):
        pipeline.read_source(tmp_path, "sample")

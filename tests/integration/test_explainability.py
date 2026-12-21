import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from freshmind.data.acquisition import sha256
from freshmind.reconstruction.loading import verify_artifact


@pytest.mark.real_data
def test_full_explanation_integrity_and_reproducibility(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from freshmind.explainability.pipeline import generate
    from freshmind.explainability.schemas import ExplanationRequest, retrieve
    from freshmind.optimization.inventory import Scenario
    from freshmind.optimization.planner import PlannerRequest, recommend

    root = Path(__file__).resolve().parents[2]
    artifact = root / "data/processed/explainability-v1/june06"
    receipt = verify_artifact(artifact)
    assert (
        receipt["summary_rows"] == 100000
        and receipt["ridge_details"] == 50000
        and receipt["neural_details"] == 500
        and receipt["ig_failed"] == 0
    )
    assert (
        receipt["neural_full_prediction_max_error"] <= 1e-6
        and receipt["linear_prediction_max_error"] <= 1e-6
    )
    summary = pd.read_parquet(artifact / "summaries.parquet")
    assert (
        summary.target_date.eq(pd.Timestamp("2024-06-06")).all()
        and summary.history_cutoff.eq(pd.Timestamp("2024-06-05")).all()
    )
    assert (
        not summary.duplicated(["store_id", "product_id", "model"]).any()
        and summary.groupby("model").size().eq(50000).all()
    )
    member = summary.iloc[0]
    sample = pd.read_parquet(artifact / "representative-members.parquet")
    uncached = (
        summary.loc[summary.model == "DL-B"]
        .merge(sample, on=["store_id", "product_id"], how="left", indicator=True)
        .query("_merge == 'left_only'")
        .iloc[0]
    )
    for row in (member, uncached):
        request = ExplanationRequest(
            int(row.store_id),
            int(row.product_id),
            date(2024, 6, 6),
            row.model,
            detail="detailed",
        )
        response = retrieve(root, request)
        encoded = json.dumps(response.to_dict(), allow_nan=False)
        assert encoded and response.local is not None
        assert abs(response.inventory["reconciliation_error"]) < 1e-9
        direct = recommend(
            root / "data/processed/inventory-v1/final",
            PlannerRequest(
                request.store_id,
                request.product_id,
                request.forecast_date,
                request.model,
                Scenario(stock=0.5, incoming=0.5),
            ),
        )
        assert response.scenarios[0]["updated_order"] == direct.recommendation.order
    with pytest.raises(ValueError, match="Unsupported"):
        retrieve(root, ExplanationRequest(0, 4, date(2024, 6, 7), "A"))
    with pytest.raises(ValueError, match="Unsupported"):
        retrieve(root, ExplanationRequest(0, 4, date(2024, 6, 6), "unknown"))
    summary_response = retrieve(
        root,
        ExplanationRequest(
            int(member.store_id), int(member.product_id), date(2024, 6, 6), "A"
        ),
    )
    assert summary_response.local is None
    with pytest.raises(ValueError, match="Unknown"):
        retrieve(root, ExplanationRequest(-1, -1, date(2024, 6, 6), "A"))
    with pytest.raises(ValueError, match="Incompatible"):
        retrieve(
            root,
            ExplanationRequest(
                int(member.store_id),
                int(member.product_id),
                date(2024, 6, 6),
                "A",
                forecast_version="wrong",
            ),
        )

    # Repeat the explanation publication only, in isolated scratch, to verify logical stability.
    class RootView:
        def __truediv__(self, path):
            if str(path) == "data/processed/explainability-v1":
                return tmp_path / "replay"
            return root / path

    rebuilt = generate(RootView())
    assert generate(RootView()) == rebuilt
    for name in (
        "summaries.parquet",
        "ridge-contributions.parquet",
        "neural-contributions.parquet",
        "neural-fidelity.parquet",
        "ridge-global.csv",
        "neural-global.csv",
    ):
        assert sha256(artifact / name) == sha256(rebuilt / name)

    # Simulate a publication failure after staging and ensure no partial result remains.
    class FailureView:
        def __truediv__(self, path):
            return (
                tmp_path / "failed"
                if str(path) == "data/processed/explainability-v1"
                else root / path
            )

    original_rename = Path.rename

    def fail_rename(self, target):
        if self.name == "result" and Path(target).name == "june06":
            raise OSError("fixture publication failure")
        return original_rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_rename)
    with pytest.raises(OSError, match="fixture publication failure"):
        generate(FailureView())
    assert not list((tmp_path / "failed").iterdir())

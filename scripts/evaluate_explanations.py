"""Independent artifact diagnostics and bounded reference-sensitivity checks."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from freshmind.data.acquisition import sha256
from freshmind.deep_learning.models import DemandLSTM
from freshmind.explainability.neural import adaptive, output
from freshmind.optimization.calibration import LSTM
from freshmind.reconstruction.loading import verify_artifact


def evaluate(root):
    parent = root / "data/processed/explainability-v1"
    source = parent / "june06"
    m = verify_artifact(source)
    final = parent / "evaluation"
    if final.exists():
        verify_artifact(final)
        return final
    primary = pd.read_parquet(source / "neural-fidelity.parquet")
    alternate = pd.read_parquet(source / "neural-alt-fidelity.parquet")
    details = pd.read_parquet(source / "neural-contributions.parquet")
    alt = pd.read_parquet(source / "neural-alt-contributions.parquet")
    sample = alternate[["store_id", "product_id"]]
    matched = details.merge(
        sample, on=["store_id", "product_id"], validate="many_to_one"
    )
    a = matched.groupby("lag_days").demand_contribution.agg(lambda x: x.abs().mean())
    b = alt.groupby("lag_days").demand_contribution.agg(lambda x: x.abs().mean())
    rank = float(a.rank().corr(b.rank()))
    unit = root / LSTM
    verify_artifact(unit)
    weights = torch.load(unit / "weights.pt", weights_only=True, map_location="cpu")
    model = DemandLSTM(weights["hidden"])
    model.load_state_dict(weights["weights"])
    model.eval()
    torch.set_num_threads(1)
    members = pd.read_parquet(source / "members.parquet")
    idx = pd.MultiIndex.from_frame(members).get_indexer(
        pd.MultiIndex.from_frame(sample)
    )
    assert (idx >= 0).all()
    seq = np.load(source / "sequence.npy", mmap_mode="r", allow_pickle=False)
    calendar = np.load(source / "calendar.npy", mmap_mode="r", allow_pickle=False)
    try:
        x = torch.from_numpy(np.array(seq[idx[:16]]))
        cal = torch.from_numpy(np.array(calendar[idx[:16]]))
    finally:
        seq._mmap.close()
        calendar._mmap.close()
    shortened = x.clone()
    shortened[:, :14, :] = 0
    short = adaptive(model, shortened, cal, weights["scale"], m["configuration"])
    with torch.no_grad():
        original = output(model, x, cal, weights["scale"]).numpy()
    summary = dict(
        reference_rank_correlation=rank,
        primary_mean_absolute_residual=float(primary.residual.abs().mean()),
        primary_p95_absolute_residual=float(primary.residual.abs().quantile(0.95)),
        primary_max_absolute_residual=float(primary.residual.abs().max()),
        initial_mean_absolute_residual=float(primary.initial_residual.abs().mean()),
        alternate_max_absolute_residual=float(alternate.residual.abs().max()),
        short_history_synthetic_cases=len(shortened),
        short_history_mean_absolute_prediction_change=float(
            np.abs(original - short["prediction"]).mean()
        ),
        short_history_failed=int((~short["passed"]).sum()),
        windows={
            str(k): dict(
                mean_absolute_ig=float(primary[f"ig_{k}"].abs().mean()),
                mean_absolute_ablation=float(primary[f"ablation_{k}"].abs().mean()),
                mean_absolute_difference=float(
                    (primary[f"ig_{k}"] - primary[f"ablation_{k}"]).abs().mean()
                ),
            )
            for k in (1, 7, 14, 28)
        },
    )
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        (stage / "diagnostics.json").write_text(json.dumps(summary, indent=2))
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    source_sha256=sha256(source / "manifest.json"),
                    physical={"diagnostics.json": sha256(stage / "diagnostics.json")},
                ),
                indent=2,
            )
        )
        stage.rename(final)
    return final


if __name__ == "__main__":
    print(evaluate(Path(__file__).resolve().parents[1]))

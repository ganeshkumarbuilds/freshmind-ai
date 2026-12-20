import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from freshmind.data.acquisition import sha256
from freshmind.reconstruction.evaluation import reconcile, score
from freshmind.reconstruction.loading import verify_artifact
from freshmind.reconstruction.pipeline import (
    configuration,
    sample_indices,
    select_method,
)


def supplemental(root, reconstruction):
    final = reconstruction.parent / "synthetic-diagnostics-v2"
    if final.exists():
        verify_artifact(final)
        return final
    source = reconstruction.parent / "source-arrays-v1"
    verify_artifact(source)
    members = pd.read_parquet(source / "members.parquet")
    cfg, digest = configuration(root)
    sales = np.load(source / "sales.npy", mmap_mode="r", allow_pickle=False)
    flags = np.load(source / "flags.npy", mmap_mode="r", allow_pickle=False)
    try:
        method, metrics = select_method(
            sales,
            flags,
            members.product_id.to_numpy(),
            sample_indices(root, members),
            cfg,
        )
    finally:
        sales._mmap.close()
        flags._mmap.close()
    prior = verify_artifact(reconstruction)
    assert method == prior["method"]
    baseline = pd.read_csv(reconstruction / "synthetic-metrics.csv")
    np.testing.assert_allclose(
        metrics.loc[metrics.cohort == "all", "wape"],
        baseline.loc[baseline.cohort == "all", "wape"],
        rtol=1e-12,
    )
    with tempfile.TemporaryDirectory(dir=final.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        metrics.to_csv(stage / "synthetic-metrics.csv", index=False)
        (stage / "manifest.json").write_text(
            json.dumps(
                dict(
                    method=method,
                    configuration_sha256=digest,
                    reconstruction_sha256=sha256(reconstruction / "manifest.json"),
                    physical={
                        "synthetic-metrics.csv": sha256(stage / "synthetic-metrics.csv")
                    },
                ),
                indent=2,
            )
        )
        stage.rename(final)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconstruction", type=Path, required=True)
    parser.add_argument("--forecast", type=Path)
    args = parser.parse_args()
    print(f"Reconciled hourly rows: {reconcile(args.reconstruction)}")
    if args.forecast:
        print(
            score(
                Path(__file__).resolve().parents[1], args.reconstruction, args.forecast
            )
        )
        print(supplemental(Path(__file__).resolve().parents[1], args.reconstruction))

"""Run the training-only FreshMind EDA and publish its tables, figures and manifest."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import psutil

from freshmind.data.acquisition import settings
from freshmind.data.pipeline import peak_rss
from freshmind.eda.loading import LIMIT
from freshmind.eda.pipeline import analyze, fingerprint
from freshmind.eda.reporting import write_reports
from freshmind.eda.visualization import render


def main():
    root = Path(__file__).resolve().parents[1]
    defaults = settings(root / "configs/eda.toml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scope", choices=["sample", "development"], default="development"
    )
    parser.add_argument("--batch-size", type=int, default=defaults["batch_size"])
    parser.add_argument("--cutoff", default=defaults["latest_cutoff"])
    parser.add_argument("--seed", type=int, default=defaults["sample_seed"])
    parser.add_argument(
        "--figures", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    canonical = args.scope == "development" and args.cutoff == LIMIT and args.figures
    out = (
        args.output_dir
        or (
            root / "reports"
            if canonical
            else root / ".cache" / f"eda-{args.scope}-{args.cutoff}"
        )
    ).resolve()
    if out.is_relative_to(root / "data"):
        parser.error("EDA outputs must be separate from dataset storage")
    opened = Counter()

    def audit(event, values):
        if (
            event == "open"
            and isinstance(values[0], str)
            and values[0].lower().endswith(".parquet")
        ):
            name = Path(values[0]).name
            if name.lower() == "eval.parquet":
                raise PermissionError("Evaluation file access denied")
            opened[name] += 1

    sys.addaudithook(audit)
    start = time.perf_counter()
    available = psutil.virtual_memory().available
    result = analyze(root, args.scope, args.cutoff, args.batch_size, args.seed)
    digest = fingerprint(result)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out, prefix=".eda-stage-") as tmp:
        stage = Path(tmp)
        if args.figures:
            render(result, stage / "figures" / "eda")
        write_reports(result, stage, args.figures)
        files = sorted(p for p in stage.rglob("*") if p.is_file())
        manifest = {
            **result["meta"],
            "statistics_sha256": digest,
            "figures_enabled": args.figures,
            "opened_parquet": dict(opened),
            "git_head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip(),
            "packages": {
                n: version(n)
                for n in (
                    "numpy",
                    "pandas",
                    "pyarrow",
                    "matplotlib",
                    "seaborn",
                    "psutil",
                )
            },
            "outputs": [p.relative_to(stage).as_posix() for p in files],
            "runtime": {
                "utc": datetime.now(UTC).isoformat(),
                "seconds": round(time.perf_counter() - start, 3),
                "peak_process_bytes": peak_rss(),
                "available_before_bytes": available,
                "peak_staged_output_bytes": sum(p.stat().st_size for p in files),
                "analytical_spill_bytes": 0,
            },
        }
        for path in files:
            dest = out / path.relative_to(stage)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, dest)
        path = stage / "analysis-manifest.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (out / ".eda").mkdir(exist_ok=True)
        os.replace(path, out / ".eda" / path.name)
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in (
                    "scope",
                    "n",
                    "cutoff",
                    "statistics_sha256",
                    "opened_parquet",
                    "runtime",
                )
            }
        )
    )


if __name__ == "__main__":
    main()

"""Run the frozen sample-first Phase 8 machine-learning experiment."""

import argparse
from pathlib import Path

from freshmind.forecasting.ml_pipeline import build

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("sample", "development"), required=True)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()
    result = build(ROOT, args.scope, args.batch_size)
    print(f"Published Phase 8 artifact: {result.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

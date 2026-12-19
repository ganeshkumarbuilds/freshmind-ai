import argparse
from pathlib import Path

from freshmind.forecasting.pipeline import build

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", required=True, choices=["sample", "development"])
    parser.add_argument("--batch-size", type=int, default=8192)
    args = parser.parse_args()
    print(build(Path(__file__).resolve().parents[1], args.scope, args.batch_size))

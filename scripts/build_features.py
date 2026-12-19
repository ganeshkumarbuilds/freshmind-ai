"""Build the pinned next-day feature artifacts."""

import argparse
from pathlib import Path

from freshmind.features.pipeline import build

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=["sample", "development"], required=True)
    parser.add_argument("--batch-size", type=int, default=10000)
    args = parser.parse_args()
    print(build(Path(__file__).resolve().parents[1], args.scope, args.batch_size))

import argparse
from pathlib import Path

from freshmind.reconstruction.forecasting import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("sample", "development"), required=True)
    parser.add_argument("--reconstruction", type=Path, required=True)
    args = parser.parse_args()
    print(train(Path(__file__).resolve().parents[1], args.scope, args.reconstruction))

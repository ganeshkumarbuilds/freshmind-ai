import argparse
from pathlib import Path

from freshmind.reconstruction.pipeline import reconstruct

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("sample", "development"), required=True)
    args = parser.parse_args()
    print(reconstruct(Path(__file__).resolve().parents[1], args.scope))

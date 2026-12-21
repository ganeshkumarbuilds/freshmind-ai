import argparse
from pathlib import Path

from freshmind.optimization.simulation import simulate

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scope", choices=("sample", "development"), required=True)
    args = p.parse_args()
    print(simulate(Path(__file__).resolve().parents[1], args.scope))

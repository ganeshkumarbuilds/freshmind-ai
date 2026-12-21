from pathlib import Path

from freshmind.deep_learning.pipeline import run

if __name__ == "__main__":
    print(run(Path(__file__).resolve().parents[1]))

from pathlib import Path

from freshmind.deep_learning.evaluation import score

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(score(root, root / "data/processed/deep-learning-v1"))
